# Fine-tuning a Kraken recognition model as Kraken 7.2's `ketos train` trains a model it loads (`-i`), with its
# defaults: the lines of ALTO or PAGE files and their transcriptions, the texts normalised as Kraken's training data
# normalises them, batches of shuffled lines, the CTC loss with dropout, the gradient clipped to a norm of 1, AdamW (by
# Optimisers.jl, with PyTorch's rule) at a constant learning rate, the character accuracy on validation lines after each epoch, and early stopping,
# the model of the best epoch kept. No augmentation.

"""
	TrainingLine

A line to train or validate on: its image, cut, in grey, scaled to the model's height and padded (width, height), and
its text as Kraken's training data has it.
"""
struct TrainingLine
	image::Matrix{UInt8}
	text::String
end

"""Whether `c` is a character of a right-to-left script (the blocks of Hebrew, Arabic, Syriac, Thaana, N'Ko and others)."""
function right_to_left(c::Char)
	u = UInt32(c)
	0x0590 <= u <= 0x08FF || 0xFB1D <= u <= 0xFDFF || 0xFE70 <= u <= 0xFEFF || 0x10800 <= u <= 0x10FFF || 0x1E800 <= u <= 0x1EFFF
end

"""
The text of a line as Kraken's training data has it: in the Unicode normalization `form` (`:NFD`, `:NFC`, `:NFKD`,
`:NFKC`, or `nothing` for none), every whitespace character a space, and stripped. Kraken also puts right-to-left text in
display order; such text is an error here.
"""
function training_text(text::AbstractString, form)
	form === nothing || (text = Base.Unicode.normalize(text, form))
	text = String(strip(map(c -> isspace(c) ? ' ' : c, text)))
	any(right_to_left, text) &&
		throw(ArgumentError("HistoricalATR does not put right-to-left text in display order as Kraken does: $(repr(text))"))
	text
end

"""
The lines of the ALTO or PAGE files `paths` that Kraken trains on, cut and scaled for `model`, and the number of lines
left out: those without text (after normalisation) or without a boundary, and those that cannot be cut.
"""
function training_lines(model::Recognizer, paths::AbstractVector{<:AbstractString}, form)
	pages = Vector{Vector{TrainingLine}}(undef, length(paths))
	skipped = zeros(Int, length(paths))
	Threads.@threads :dynamic for k in eachindex(paths)
		page = read_page(paths[k])
		image = read_image(page.image)
		lines = TrainingLine[]
		for line in page.lines
			text = training_text(line.text, form)
			if isempty(text) || line.boundary === nothing
				skipped[k] += 1
				continue
			end
			scaled = try
				cut = cut_line(image, line.baseline, line.boundary)
				w, h = size(cut, 2), size(cut, 3)
				(w == 0 || h == 0 || trunc(Int, w * model.height / h) == 0) && throw(ArgumentError("an empty line"))
				scaled_line(cut, model.height)
			catch error
				error isa ArgumentError || rethrow()
				nothing
			end
			if scaled === nothing
				skipped[k] += 1
				continue
			end
			push!(lines, TrainingLine(scaled, text))
		end
		pages[k] = lines
	end
	reduce(vcat, pages; init = TrainingLine[]), sum(skipped; init = 0)
end

"""
`model` with an output label for each of `characters` (strings) after its last, in their order, as Kraken's `--resize
union` adds them: a row of the output layer for each, drawn from PyTorch's Xavier uniform distribution with `rng`, and
a bias of 0.
"""
function add_labels(model::Recognizer, characters::Vector{String}, rng)
	isempty(characters) && return model
	output = model.layers[end]
	output isa Linear || throw(ArgumentError("The last layer of the model is not an output layer to add labels to."))
	inputs = size(output.weight, 2)
	k = length(characters)
	bound = sqrt(6 / (inputs + k))
	rows = Float32.((2 .* rand(rng, Float32, k, inputs) .- 1) .* bound)
	layers = copy(model.layers)
	layers[end] = Linear(vcat(output.weight, rows), vcat(output.bias, zeros(Float32, k)))
	labels = length(model.codec) + k
	vgsl = replace(model.vgsl, r"O(\{\w+\})?1c\d+" => s -> replace(s, r"\d+$" => string(labels)))
	Recognizer(layers, vcat(model.codec, characters), model.height, model.channels, vgsl, model.metadata, model.file)
end

"""
The weights of `layers`, each with the number of PyTorch's parameters it stands for: 2 for an LSTM's bias, the sum of
PyTorch's two, which have the same gradient and move by the same step.
"""
function weights(layers)
	out = Tuple{Array{Float32}, Int}[]
	for layer in layers
		if layer isa Convolution || layer isa Linear
			push!(out, (layer.weight, 1), (layer.bias, 1))
		elseif layer isa BidirectionalLSTM
			for d in (layer.forward, layer.backward)
				push!(out, (d.input, 1), (d.recurrent, 1), (d.bias, 2))
			end
		end
	end
	out
end

"""
Optimisers.jl's AdamW (`couple = true`, PyTorch's rule: betas 0.9 and 0.999, epsilon 1e-8) and its state for each of
the weights of a network.
"""
struct Optimiser{R}
	rule::R
	states::Vector{Any}
end

function Optimiser(weights, learning_rate::Real, weight_decay::Real)
	rule = Optimisers.AdamW(learning_rate, (0.9, 0.999), weight_decay)
	Optimiser(rule, Any[Optimisers.init(rule, w) for (w, _) in weights])
end

"""
One step of AdamW on `weights` with their `gradients`. An LSTM's bias, the sum of PyTorch's two, takes the step of each:
twice the update of half of it, so that its weight decay is that of the two.
"""
function step!(optimiser::Optimiser, weights, gradients)
	for (k, ((w, copies), g)) in enumerate(zip(weights, gradients))
		optimiser.states[k], update = Optimisers.apply!(optimiser.rule, optimiser.states[k], copies == 1 ? w : w ./ copies, g)
		w .-= copies .* Base.Broadcast.materialize(update)
	end
end

"""
The gradients scaled to a norm of at most `limit`, as PyTorch's `clip_grad_norm_`, the norm over all of PyTorch's
parameters (an LSTM's bias counted twice); the norm before.
"""
function clip!(gradients, weights, limit::Float64)
	norm = sqrt(sum(copies * sum(abs2, Float64.(g)) for (g, (_, copies)) in zip(gradients, weights)))
	scale = min(Float32(limit) / (Float32(norm) + 1f-6), 1f0)
	foreach(g -> g .*= scale, gradients)
	norm
end

"""The number of characters (or words) to insert, delete or substitute to turn `x` into `y` (Levenshtein)."""
edit_distance(a::AbstractString, b::AbstractString) = edit_distance(collect(a), collect(b))

function edit_distance(x::AbstractVector, y::AbstractVector)
	previous = collect(0:length(y))
	current = similar(previous)
	for i in eachindex(x)
		current[1] = i
		for j in eachindex(y)
			current[j + 1] = min(previous[j + 1] + 1, current[j] + 1, previous[j] + (x[i] != y[j]))
		end
		previous, current = current, previous
	end
	previous[end]
end

"""
The character and word accuracies of `model` on `lines`, read in batches of `batch_size` as Kraken validates: 1 less the
edit distance of the text read from each line's text, summed, over the number of characters of the texts, and the same
of their words (split at whitespace).
"""
function accuracy(model::Recognizer, lines::Vector{TrainingLine}, batch_size::Int)
	layers = Tuple(model.layers)
	# each line padded to the widest of its batch
	widths = zeros(Int, length(lines))
	for batch in Iterators.partition(eachindex(lines), batch_size)
		widths[batch] .= maximum(size(lines[i].image, 1) for i in batch)
	end
	errors = zeros(Int, length(lines))
	word_errors = zeros(Int, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		x = line_input(lines[i].image)
		padded = zeros(Float32, widths[i], size(x, 1), 1, 1)
		padded[1:size(x, 2), :, 1, 1] = permutedims(x)
		logits, _ = training_logits(layers, padded, size(x, 2))
		read = transcription(decode(model, NNlib.softmax(logits; dims = 1)))
		errors[i] = edit_distance(read, lines[i].text)
		word_errors[i] = edit_distance(split(read), split(lines[i].text))
	end
	1 - sum(errors) / sum(length(line.text) for line in lines),
		1 - sum(word_errors) / sum(length(split(line.text)) for line in lines)
end

"""
	fine_tune(model, pages; validation = String[], kwargs...) -> (model, report)

`model` trained further on the text lines of `pages` (paths of ALTO or PAGE files with baselines, line polygons and
transcriptions), as Kraken 7.2's `ketos train -i` trains a model it loads, with its defaults, and without augmentation.
The lines of `validation` (other page files) measure the character accuracy after each epoch; without them, a random
tenth of the lines of `pages` does (`partition`, the share kept for training). The model given is not changed: the
model returned is the one of the epoch of best accuracy, with Kraken's metadata of a trained model (the validation
metrics of its epochs up to that one), and [`save_model`](@ref) writes it as a Core ML file that Kraken reads.

Keywords, Kraken's defaults first, but for the size of a batch:

- `batch_size = :auto`: the lines of each step of AdamW, padded to the widest, run on Julia's threads; `:auto` is the
  number of the computer's cores (`Sys.CPU_THREADS`), so that a batch keeps every core busy when Julia runs a thread on
  each; a number is that many lines. A batch is the same on every computer only as a number: with `:auto`, a computer
  with other cores trains in other steps. Kraken's default is 1; CATMuS Medieval was trained with batches of 64.
- `backend = NoAutoDiff()`: the gradient by HistoricalATR's own backward pass, written by hand for every layer; or by an
  automatic differentiation, through DifferentiationInterface: `AutoEnzyme()` or `AutoMooncake()` (with Mooncake
  loaded).
- `learning_rate = 1e-3`, `weight_decay = 0.0`: AdamW with PyTorch's rule, at a constant learning rate.
- `epochs = nothing`: training stops when the accuracy has not improved for `lag = 10` epochs, after at least
  `min_epochs = 0`; a number of epochs trains for that many.
- `normalization`: the Unicode normalization of the texts (`:NFD`, `:NFC`, `:NFKD`, `:NFKC` or `nothing`); by default the
  model's own, from its training, as CATMuS Medieval's NFD.
- `resize = :fail`: a character of the texts the model has no label for is an error; `:union` adds a label for each.
- `rng = Random.default_rng()`: the shuffling of the lines, the validation lines, the dropout and the new labels' weights.
- `verbose = true`: a line for each epoch.

`report` gives the epochs (each with its mean loss per line, character and word accuracies and seconds), the best of
them, the number of training and validation lines, the lines left out and the characters added.
"""
function fine_tune(model::Recognizer, pages::AbstractVector{<:AbstractString}; validation::AbstractVector{<:AbstractString} = String[],
		batch_size::Union{Int, Symbol} = :auto, learning_rate::Real = 1e-3, weight_decay::Real = 0.0,
		epochs::Union{Nothing, Int} = nothing, lag::Int = 10, min_epochs::Int = 0, partition::Real = 0.9,
		normalization = default_normalization(model), resize::Symbol = :fail, rng = Random.default_rng(), verbose::Bool = true,
		backend::ADTypes.AbstractADType = ADTypes.NoAutoDiff())
	batch_size === :auto && (batch_size = Sys.CPU_THREADS)
	batch_size isa Int && batch_size >= 1 ||
		throw(ArgumentError("batch_size is a number of lines (1 or more) or :auto, not $(repr(batch_size))."))
	resize in (:fail, :union) || throw(ArgumentError("resize is :fail or :union, not $(repr(resize))."))
	model.height > 0 || throw(ArgumentError("HistoricalATR trains models whose lines are scaled to a height."))
	any(layer -> layer isa GroupNorm, model.layers) &&
		throw(ArgumentError("HistoricalATR does not train a recognition model with group normalisation."))
	form = normalization === nothing ? nothing : Symbol(normalization)
	train, skipped = training_lines(model, pages, form)
	if isempty(validation)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	else
		valid, left = training_lines(model, validation, form)
		skipped += left
	end
	isempty(train) && throw(ArgumentError("No lines to train on."))
	isempty(valid) && throw(ArgumentError("No lines to validate on."))
	# the characters the model has no label for, as Kraken finds them when a text cannot be encoded
	codes = Set(model.codec)
	failing = [line.text for line in train if !can_encode(model, line.text)]
	missing_characters = sort(unique(string(c) for text in failing for c in text if !(string(c) in codes)))
	if !isempty(failing)
		resize === :fail && throw(ArgumentError("The training texts have characters the model has no label for: " *
			join(missing_characters, " ") * ". Use resize = :union to add them."))
		alphabet = Set(string(c) for line in train for c in line.text)
		missing_characters = sort([c for c in alphabet if !(c in codes)])
	end
	tuned = add_labels(deepcopy(model), missing_characters, rng)
	targets = [encode(tuned, line.text) for line in train]
	layers = Tuple(tuned.layers)
	parameters = weights(layers)
	optimiser = Optimiser(parameters, learning_rate, weight_decay)
	history = NamedTuple{(:epoch, :loss, :accuracy, :word_accuracy, :seconds), Tuple{Int, Float64, Float64, Float64, Float64}}[]
	best, best_layers, best_score = 0, deepcopy(tuned.layers), -Inf
	# Lightning's early stopping on the accuracy: once it calls for a stop, training stops when `min_epochs` are done
	score_to_beat, waiting, stopping = -Inf, 0, false
	verbose && println("Training on ", length(train), " lines, validating on ", length(valid), " lines",
		isempty(missing_characters) ? "" : ", with $(length(missing_characters)) new characters", ".")
	epoch = 0
	while epochs === nothing || epoch < epochs
		epoch += 1
		started = time()
		total = 0.0
		for batch in Iterators.partition(Random.randperm(rng, length(train)), batch_size)
			lines = [line_input(train[i].image) for i in batch]
			seeds = [rand(rng, UInt64) for _ in batch]
			loss, gradient = batch_gradient(layers, padded_lines(lines), [size(x, 2) for x in lines], targets[batch], seeds;
				backend)
			total += loss
			gradients = [g for (g, _) in weights(gradient)]
			clip!(gradients, parameters, 1.0)
			step!(optimiser, parameters, gradients)
		end
		score, words = accuracy(tuned, valid, batch_size)
		push!(history, (epoch = epoch, loss = total / length(train), accuracy = score, word_accuracy = words,
			seconds = time() - started))
		verbose && println("Epoch ", epoch, ": mean loss ", round(total / length(train); digits = 4), ", accuracy ",
			round(score; digits = 4), ", ", round(time() - started; digits = 1), " s")
		verbose && flush(stdout)
		if score > best_score
			best, best_layers, best_score = epoch, deepcopy(tuned.layers), score
		end
		epochs === nothing || continue
		# a stop at an accuracy of 1, or after `lag` epochs without a better one
		if score >= 1
			stopping = true
		elseif score > score_to_beat
			score_to_beat, waiting = score, 0
		else
			waiting += 1
			stopping |= waiting >= lag
		end
		stopping && epoch >= min_epochs && break
	end
	result = Recognizer(best_layers, tuned.codec, tuned.height, tuned.channels, tuned.vgsl,
		trained_metadata(tuned, history[1:best], train), tuned.file)
	result, (epochs = history, best = best, training_lines = length(train), validation_lines = length(valid),
		skipped_lines = skipped, added_characters = missing_characters)
end

"""
Kraken's metadata of a model it has trained, from that of `model`, the model it loaded: the validation metrics of the
`epochs` (counted from 0), in place of those of its earlier training, the image mode of the training `lines` (`1` when
every one has two shades only, else `L`), the line images of today's line extraction, and its codec and VGSL
specification, as Kraken 7.2 keeps them in its metadata too. The parameters of the earlier training (`hyper_params`) are
kept, with the normalization of its texts.
"""
function trained_metadata(model::Recognizer, epochs, lines::Vector{TrainingLine})
	out = copy(model.metadata)
	out["metrics"] = Any[Any[e.epoch - 1, Dict{String, Any}("val_accuracy" => e.accuracy, "val_word_accuracy" => e.word_accuracy,
		"val_metric" => e.accuracy)] for e in epochs]
	out["accuracy"] = Any[]
	out["one_channel_mode"] = all(line -> length(unique(line.image)) == 2, lines) ? "1" : "L"
	out["legacy_polygons"] = false
	out["model_type"] = "recognition"
	out["codec"] = codec_map(model)
	out["vgsl"] = model.vgsl
	out
end

"""The codec of `model` as Kraken saves it, each text with its label (the blank, label 0, has none)."""
codec_map(model::Recognizer) = Dict(code => [label - 1] for (label, code) in enumerate(model.codec) if !isempty(code))

"""The Unicode normalization of the texts `model` was trained on, from its metadata, or `nothing`."""
function default_normalization(model::Recognizer)
	parameters = get(model.metadata, "hyper_params", nothing)
	parameters === nothing && return nothing
	form = get(parameters, "normalization", nothing)
	form isa AbstractString && !isempty(form) ? Symbol(form) : nothing
end

"""Whether the codec of `model` encodes `text`."""
function can_encode(model::Recognizer, text::AbstractString)
	try
		encode(model, text)
		true
	catch error
		error isa ArgumentError || rethrow()
		false
	end
end
