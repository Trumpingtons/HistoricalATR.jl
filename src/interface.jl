# The interface of the models HistoricalATR reads: what a recognition model and a segmentation model each provide, so
# that recognize, fine_tune and segment work with any kind of model that implements it. Kraken's models, read from
# either of the formats Kraken saves (Core ML and safetensors), are LineRecognizer and BaselineSegmenter, named before
# 0.2.8 KrakenRecognizer and KrakenSegmenter.

"""
	AbstractRecognizer

A text recognition model. A kind of model implements:

- `line_image(model, cut)`: the line image `cut` (bands, width, height, as `cut_line` cuts it) prepared as the model
  reads it, or `nothing` for a line it cannot read; fine-tuning keeps these images, and may augment them;
- `network_input(model, image)`: that prepared image as the network takes it, a matrix (height, width) of `Float32`;
- `network_output(model, input)`: the network's output on it, the probability of each label (rows, the blank first) at
  each step along the line (columns);
- `decode(model, output)`: the characters read from that output, as a `Vector{Character}`.

Fine-tuning (`fine_tune`, `ctc_loss`, `ctc_gradient`), which trains the network with the CTC loss, also needs:

- `labels(model)`: the text of each output label, `""` for the blank, label 0, the first;
- `network_layers(model)`: the layers of the network, in order, each holding its weights, which fine-tuning changes in
  place, and computing its forward pass in training (`training_layer`) and, without automatic differentiation, its
  backward pass (`layer_forward`, `layer_backward!`); the last is the output layer, a `Linear`, to which fine-tuning
  adds labels or from which it removes them;
- `with_layers(model, layers, labels)`: the model with those layers and output labels;
- optionally `record_training(model, epochs, lines)`, the model with the record of its training (by default the model
  as it is), and `default_normalization(model)`, the Unicode normalization of its texts (by default `nothing`).

Saving needs `save_model(path, model)`.
"""
abstract type AbstractRecognizer end

"""
	AbstractSegmenter

A layout analysis model, which finds the text lines and regions of a page. A kind of model implements:

- `segmentation_input(model, image)`: the page `image` (bands, width, height) prepared for the network;
- `network_output(model, prepared; kwargs...)`: the network's output on it;
- `segment_output(model, output, prepared, image; path, text_direction)`: the lines and regions of the page, as a
  `Segmentation`, from that output.
"""
abstract type AbstractSegmenter end

"""
	line_image(model::AbstractRecognizer, cut) -> image or nothing

The line image `cut` (bands, width, height) prepared as `model` reads it, or `nothing` for a line it cannot read.
"""
function line_image end

"""
	network_input(model::AbstractRecognizer, image) -> Matrix{Float32}

The prepared line image `image` (from `line_image`) as the network of `model` takes it (height, width).
"""
function network_input end

"""
	network_output(model, input; kwargs...)

The output of the network of `model` on `input`: for a recognition model, the probability of each label (rows, the
blank first) at each step along the line (columns); for a segmentation model, what its `segment_output` reads.
"""
function network_output end

"""
	labels(model::AbstractRecognizer) -> Vector{String}

The text of each output label of `model`, `""` for the blank, label 0, the first.
"""
function labels end

"""
	network_layers(model::AbstractRecognizer) -> Vector{Any}

The layers of the network of `model`, in order, each holding its weights.
"""
function network_layers end

"""
	with_layers(model::AbstractRecognizer, layers, labels) -> AbstractRecognizer

`model` with the network `layers` and the output labels `labels`, as fine-tuning changes them.
"""
function with_layers end

"""
	record_training(model::AbstractRecognizer, epochs, lines) -> AbstractRecognizer

`model` with the record of the training that made it: the `epochs` of `fine_tune`'s report and the training `lines`.
By default, `model` as it is.
"""
record_training(model::AbstractRecognizer, epochs, lines) = model

"""
	default_normalization(model::AbstractRecognizer) -> Union{Symbol, Nothing}

The Unicode normalization of the texts `model` was trained on (`:NFC`, `:NFD`, `:NFKC`, `:NFKD`), or `nothing`: by
default `nothing`.
"""
default_normalization(model::AbstractRecognizer) = nothing

"""
	segment_output(model::AbstractSegmenter, output, prepared, image; path = "", text_direction = "horizontal-lr")
		-> Segmentation

The lines and regions of the page `image` from the output `output` of the network of `model` on `prepared`.
"""
function segment_output end
