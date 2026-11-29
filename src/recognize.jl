# Ported from Kraken 7.2 (kraken/rpred.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Reading the lines of a page: the page image as bytes, and the text of each line as Kraken 7.2's `rpred` reads it.

"""
	read_image(path) -> Array{UInt8, 3}

The image at `path` as bytes (bands, width, height): one band for a grey image, three (red, green, blue) for any other,
whose alpha, if any, is dropped.
"""
read_image(path::AbstractString) = image_bytes(FileIO.load(path))

function image_bytes(img::AbstractMatrix{<:ColorTypes.Colorant})
	height, width = size(img)
	if eltype(img) <: Union{ColorTypes.AbstractGray, ColorTypes.TransparentGray}
		out = Array{UInt8}(undef, 1, width, height)
		for y in 1:height, x in 1:width
			out[1, x, y] = reinterpret(ColorTypes.gray(ColorTypes.Gray{FixedPointNumbers.N0f8}(img[y, x])))
		end
	else
		out = Array{UInt8}(undef, 3, width, height)
		for y in 1:height, x in 1:width
			c = ColorTypes.RGB{FixedPointNumbers.N0f8}(img[y, x])
			out[1, x, y] = reinterpret(ColorTypes.red(c))
			out[2, x, y] = reinterpret(ColorTypes.green(c))
			out[3, x, y] = reinterpret(ColorTypes.blue(c))
		end
	end
	out
end

"""
	Prediction

The text read on a line: the line's `id`, the `text` and its `characters`, empty when the line could not be read.
"""
struct Prediction
	id::String
	text::String
	characters::Vector{Character}
end

"""
The characters read on `line` of `image`, none where Kraken emits an empty record: a line without a boundary, one it
cannot cut (outside the image, or a baseline shorter than 5 pixels), and one whose image is empty or of a single shade.
"""
function read_line(model::AbstractRecognizer, image::Array{UInt8, 3}, line::TextLine)
	line.boundary === nothing && return Character[]
	cut = try
		cut_line(image, line.baseline, line.boundary)
	catch error
		error isa ArgumentError || rethrow()
		return Character[]
	end
	prepared = line_image(model, cut)
	prepared === nothing && return Character[]
	x = network_input(model, prepared)
	minimum(x) == maximum(x) && return Character[]
	decode(model, network_output(model, x))
end

"""
The characters of a line read in display order, as the network reads them, put in logical order, the order of
reading, as Kraken's `rpred` puts them: Kraken's Unicode Bidirectional Algorithm applied to the text read, each
character keeping its columns and confidence, with the base direction `base_direction` (`:L`, `:R`, or `nothing` for
that of the first strong character). The characters are returned as they are when the order does not change them, as
on a line of a left-to-right script alone.
"""
function logical_order(characters::Vector{Character}, base_direction::Union{Nothing, Symbol} = nothing)
	# each code point of the text read, with the character it belongs to
	owners = [k for (k, c) in enumerate(characters) for _ in c.text]
	text = transcription(characters)
	display, order = Bidi.display_map(text, base_direction)
	display == text && order == eachindex(owners) && return characters
	[Character(string(c), characters[owners[i]].first, characters[owners[i]].last, characters[owners[i]].confidence)
		for (c, i) in zip(display, order)]
end

"""
	recognize(model, image, lines; reorder = true, base_direction = nothing) -> Vector{Prediction}
	recognize(model, page::Page; ...) -> Vector{Prediction}
	recognize(model, path; ...) -> Vector{Prediction}

The text of each of `lines` (text lines with their baselines and boundaries) of `image` (bands, width, height), read by
`model`, any `AbstractRecognizer`: each line cut out along its baseline and boundary, prepared for the network
(`line_image`, `network_input`), read by it (`network_output`) and decoded (`decode`); with a Kraken model, as Kraken
reads it, decoded greedily. With `reorder`, the line is put in logical order, the order of reading, by Kraken's
Unicode Bidirectional Algorithm, as `kraken ocr` does by default (`--reorder`), which a line of Hebrew, Syriac or
Arabic needs, the network reading it from left to right; a line of a left-to-right script alone is the same in both
orders. `base_direction` is the direction of a line where its characters do not settle it (`--base-dir`): `:L`, `:R`,
or `nothing`, Kraken's `auto`, that of its first strong character. A line the model cannot read gives an empty
prediction. With a `page` or the `path`
of its ALTO or PAGE file, the lines of that page, on its image. The lines are read on Julia's threads.
"""
function recognize(model::AbstractRecognizer, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; reorder::Bool = true,
		base_direction::Union{Nothing, Symbol} = nothing)
	base_direction in (nothing, :L, :R) || throw(ArgumentError("base_direction is :L, :R or nothing, not $(repr(base_direction))."))
	predictions = Vector{Prediction}(undef, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		characters = read_line(model, image, lines[i])
		reorder && (characters = logical_order(characters, base_direction))
		predictions[i] = Prediction(lines[i].id, transcription(characters), characters)
	end
	predictions
end

recognize(model::AbstractRecognizer, page::Page; kwargs...) = recognize(model, read_image(page.image), page.lines; kwargs...)

recognize(model::AbstractRecognizer, path::AbstractString; kwargs...) = recognize(model, read_page(path); kwargs...)

"""
	write_predictions(path, page, predictions)

Writes the text read on each line of `page` to the JSON file at `path`: the page's `image`, `width` and `height`, and for
each line its `id`, `baseline` and `boundary` (lists of [x, y] points, the boundary `null` when the file gives none), the
`text` read and the `transcription` the page file gives (empty when none).
"""
function write_predictions(path::AbstractString, page::Page, predictions::AbstractVector{Prediction})
	length(predictions) == length(page.lines) || throw(ArgumentError("$(length(predictions)) predictions for $(length(page.lines)) lines"))
	points(v) = v === nothing ? nothing : [[x, y] for (x, y) in v]
	lines = [Dict("id" => l.id, "baseline" => points(l.baseline), "boundary" => points(l.boundary), "text" => p.text, "transcription" => l.text)
		for (l, p) in zip(page.lines, predictions)]
	write(path, JSON.json(Dict("image" => page.image, "width" => page.width, "height" => page.height, "lines" => lines)))
	path
end
