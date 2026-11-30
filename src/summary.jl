# A description of a Kraken model, for a reader that does not run Julia: its layers in their order, each with what it
# computes, its number of weights and the shape of what it gives; for a recognition model every label of its output with
# its text, its code points and its Unicode category, for a segmentation model every kind of object it finds.

"""
	write_model_summary(path, model; name = "") -> path

Write to `path` a JSON description of the recognition model `model`: its VGSL specification, the height and channels of
the line image it reads, its layers in their order, and its alphabet, every label of its output. A layer gives its kind
(`convolution`, `groupnorm`, `maxpool`, `dropout`, `reshape`, `lstm` or `linear`), what it computes (the kernel and
filters of a convolution, the window of a pooling, the units of an LSTM...), its number of weights and the height and
channels of its output, and by how much it divides the width of the line. A label gives its number (0 is the blank),
its text, its code points, the Unicode category of its first character, and its kind: `blank`, `latin` (a letter of
a to z, upper or lower case), `letter` (any other letter), `mark` (a combining mark, written after the letter it
stands on), `digit` (a number of any script) or `sign` (punctuation, symbols and spaces).

```julia
model = load_model(:catmus_medieval)
write_model_summary("catmus_medieval.model.json", model; name = "CATMuS Medieval 1.6.2")
```
"""
function write_model_summary(path::AbstractString, model::KrakenRecognizer; name::AbstractString = "")
	write(path, JSON.json(model_summary(model, name)))
	path
end

"""
	write_model_summary(path, segmenter; name = "") -> path

Write to `path` a JSON description of the segmentation model `segmenter`, as for a recognition model, with `classes` in
place of the alphabet: every kind of object the model finds, with the channel of the network's output that maps it and
its group, `aux` (the starts and ends of the lines), `baselines` (a kind of line) or `regions` (a kind of region); and
whether its lines are toplines and the regions that bound the outlines of the lines. Its layers are run on a page of
the height it scales pages to, so the height of each layer's output is that of the page scaled, divided as the layers
divide it.

```julia
segmenter = load_segmenter(:kraken_default)
write_model_summary("kraken_default_segmentation.model.json", segmenter; name = "Kraken's Default Segmentation Model")
```
"""
function write_model_summary(path::AbstractString, model::KrakenSegmenter; name::AbstractString = "")
	write(path, JSON.json(model_summary(model, name)))
	path
end

"""The description of `model` that `write_model_summary` writes, as a dictionary."""
function model_summary(model::KrakenRecognizer, name::AbstractString)
	layers = layers_summary(model.layers, model.height, model.channels, 512)
	labels = [label_summary(index - 1, text) for (index, text) in enumerate(model.codec)]
	Dict("name" => name, "model_type" => "recognition", "vgsl" => model.vgsl,
		"input" => Dict("height" => model.height, "channels" => model.channels),
		"layers" => layers, "weights" => sum(layer -> layer["weights"], layers; init = 0), "labels" => labels)
end

function model_summary(model::KrakenSegmenter, name::AbstractString)
	layers = layers_summary(model.layers, model.height, model.channels, 64)
	classes = [Dict("group" => group, "name" => class, "channel" => channel)
		for group in ("aux", "baselines", "regions") if haskey(model.class_mapping, group)
		for (class, channel) in model.class_mapping[group]]
	sort!(classes; by = class -> class["channel"])
	Dict("name" => name, "model_type" => "segmentation", "vgsl" => model.vgsl,
		"input" => Dict("height" => model.height, "channels" => model.channels),
		"layers" => layers, "weights" => sum(layer -> layer["weights"], layers; init = 0), "classes" => classes,
		"topline" => model.topline, "bounding_regions" => model.bounding_regions)
end

# The layers of a network that reads images `height` high in `channels` channels, run on an empty image `width` wide
# (wide enough that the poolings and strides divide it exactly) for the shapes of their outputs
function layers_summary(network::AbstractVector, height::Int, channels::Int, width::Int)
	x = zeros(Float32, width, height, channels, 1)
	layers = Dict{String, Any}[]
	for layer in network
		x = layer(x)
		description = layer_summary(layer)
		description["output"] = Dict("height" => size(x, 2), "channels" => size(x, 3), "width_divisor" => max(1, round(Int, width / size(x, 1))))
		push!(layers, description)
	end
	layers
end

# What each kind of layer computes, and its number of weights; NNlib's (width, height) read as (height, width)
layer_summary(layer::Convolution) = Dict{String, Any}("kind" => "convolution", "kernel" => [size(layer.weight, 2), size(layer.weight, 1)],
	"filters" => size(layer.weight, 4), "stride" => [layer.stride[2], layer.stride[1]], "activation" => String(layer.activation),
	"weights" => length(layer.weight) + length(layer.bias))
layer_summary(layer::GroupNorm) = Dict{String, Any}("kind" => "groupnorm", "groups" => layer.groups, "weights" => length(layer.weight) + length(layer.bias))
layer_summary(layer::MaxPool) = Dict{String, Any}("kind" => "maxpool", "window" => [layer.window[2], layer.window[1]],
	"stride" => [layer.stride[2], layer.stride[1]], "weights" => 0)
layer_summary(layer::Dropout) = Dict{String, Any}("kind" => "dropout", "probability" => layer.p, "weights" => 0)
layer_summary(::Reshape) = Dict{String, Any}("kind" => "reshape", "weights" => 0)
layer_summary(layer::BidirectionalLSTM) = Dict{String, Any}("kind" => "lstm", "units" => minimum(size(layer.forward.recurrent)),
	"directions" => 2, "vertical" => layer.vertical,
	"weights" => sum(d -> length(d.input) + length(d.recurrent) + length(d.bias), (layer.forward, layer.backward)))
layer_summary(layer::Linear) = Dict{String, Any}("kind" => "linear", "outputs" => size(layer.weight, 1), "weights" => length(layer.weight) + length(layer.bias))
layer_summary(layer) = Dict{String, Any}("kind" => lowercase(string(nameof(typeof(layer)))), "weights" => 0)

"""The label `label` of an alphabet, whose text is `text` ("" for the blank)."""
function label_summary(label::Integer, text::AbstractString)
	codepoints = ["U+" * uppercase(string(UInt32(c); base = 16, pad = 4)) for c in text]
	isempty(text) && return Dict("label" => label, "text" => "", "codepoints" => codepoints, "category" => "", "kind" => "blank")
	first_character = first(text)
	category = Base.Unicode.category_abbrev(first_character)
	kind = all(c -> 'a' <= c <= 'z' || 'A' <= c <= 'Z', text) ? "latin" :
		startswith(category, 'L') ? "letter" :
		startswith(category, 'M') ? "mark" :
		startswith(category, 'N') ? "digit" : "sign"
	Dict("label" => label, "text" => text, "codepoints" => codepoints, "category" => Base.Unicode.category_string(first_character), "kind" => kind)
end
