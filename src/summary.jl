# A description of a recognition model, its layers and its alphabet, for a reader that does not run Julia: the layers in
# their order, each with what it computes, its number of weights and the shape of what it gives, and every label of its
# output with its text, its code points and its Unicode category.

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

"""The description of `model` that `write_model_summary` writes, as a dictionary."""
function model_summary(model::KrakenRecognizer, name::AbstractString)
	# The layers are run on an empty line, wide enough that the poolings divide its width exactly, for their shapes
	width = 512
	x = zeros(Float32, width, model.height, model.channels, 1)
	layers = Dict{String, Any}[]
	for layer in model.layers
		x = layer(x)
		description = layer_summary(layer)
		description["output"] = Dict("height" => size(x, 2), "channels" => size(x, 3), "width_divisor" => max(1, round(Int, width / size(x, 1))))
		push!(layers, description)
	end
	labels = [label_summary(index - 1, text) for (index, text) in enumerate(model.codec)]
	Dict("name" => name, "vgsl" => model.vgsl, "input" => Dict("height" => model.height, "channels" => model.channels),
		"layers" => layers, "weights" => sum(layer -> layer["weights"], layers; init = 0), "labels" => labels)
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
