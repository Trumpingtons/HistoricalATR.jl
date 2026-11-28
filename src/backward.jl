# The backward pass of a recognition network in training, written by hand for every layer, with no automatic
# differentiation (`backend = NoAutoDiff()`): each layer's forward pass keeps what its backward pass needs, and the
# backward pass, from the gradient of the loss with respect to the logits, adds the gradients of the layer's weights to
# its gradient and returns the gradient with respect to its input. The LSTMs' is lstm_backward!, in gradient.jl.

"""
`layer`, the `k`-th of the network, on `x` in training, as [`training_layer`](@ref) computes it: its output, the length
of the line after it (`len` before it), and what its backward pass needs.
"""
function layer_forward(layer::Convolution, x::Array{Float32, 4}, len::Int, seed, k::Int)
	dims = NNlib.DenseConvDims(x, layer.weight; stride = layer.stride, padding = layer.pad, flipkernel = true)
	y = activate(NNlib.conv(x, layer.weight, dims) .+ reshape(layer.bias, 1, 1, :, 1), layer.activation)
	y, sequence_length(layer, x, y, len), (x, y, dims)
end

function layer_forward(layer::Dropout, x::Array{Float32, 4}, len::Int, seed, k::Int)
	seed === nothing && return x, len, nothing
	mask = dropout_mask(layer, x, seed, k)
	x .* mask, len, mask
end

function layer_forward(layer::MaxPool, x::Array{Float32, 4}, len::Int, seed, k::Int)
	dims = NNlib.PoolDims(x, layer.window; stride = layer.stride, padding = 0)
	y = NNlib.maxpool(x, dims)
	y, sequence_length(layer, x, y, len), (x, y, dims)
end

function layer_forward(layer::Reshape, x::Array{Float32, 4}, len::Int, seed, k::Int)
	y = layer(x)
	y, sequence_length(layer, x, y, len), size(x)
end

function layer_forward(layer::BidirectionalLSTM, x::Array{Float32, 4}, len::Int, seed, k::Int)
	if layer.vertical
		y, saved = lstm_forward(layer, permutedims(x, (2, 1, 3, 4)))
		return permutedims(y, (2, 1, 3, 4)), len, (saved, size(x))
	end
	size(x, 2) == 1 || throw(ArgumentError("An LSTM along the width needs a height of 1 in training, not $(size(x, 2))."))
	# the line up to its own length, as in training_layer
	y, saved = lstm_forward(layer, len < size(x, 1) ? x[1:len, :, :, :] : x)
	y, len, (saved, size(x))
end

function layer_forward(layer::Linear, x::Array{Float32, 4}, len::Int, seed, k::Int)
	layer(x), len, x
end

layer_forward(layer, x, len, seed, k) =
	throw(ArgumentError("HistoricalATR has no backward pass of $(typeof(layer)) in training."))

"""
The backward pass of `layer`, from what its forward pass `saved` and `dy`, the gradient with respect to its output: the
gradients of its weights added to `grad` (of the same type), and the gradient with respect to its input returned, or
`nothing` when the layer is the network's first (`first_layer`), whose input (the line) needs none.
"""
function layer_backward!(grad::Convolution, layer::Convolution, saved, dy::Array{Float32, 4}, first_layer::Bool)
	x, y, dims = saved
	if layer.activation === :relu
		dz = dy .* (y .> 0f0)
	elseif layer.activation === :tanh
		dz = dy .* (1f0 .- y .^ 2)
	else
		# :linear, and :sigmoid, which activate leaves as it is
		dz = dy
	end
	grad.weight .+= NNlib.∇conv_filter(x, dz, dims)
	grad.bias .+= vec(sum(dz; dims = (1, 2, 4)))
	first_layer ? nothing : NNlib.∇conv_data(dz, layer.weight, dims)
end

layer_backward!(grad::Dropout, layer::Dropout, mask, dy::Array{Float32, 4}, first_layer::Bool) =
	mask === nothing ? dy : dy .* mask

function layer_backward!(grad::MaxPool, layer::MaxPool, saved, dy::Array{Float32, 4}, first_layer::Bool)
	x, y, dims = saved
	NNlib.∇maxpool(dy, y, x, dims)
end

function layer_backward!(grad::Reshape, layer::Reshape, shape, dy::Array{Float32, 4}, first_layer::Bool)
	# the reshape moves values without changing them: each value of dy goes back where its value came from
	source = reshape_layer(layer, reshape(collect(1:prod(shape)), shape))
	dx = Array{Float32, 4}(undef, shape)
	dx[vec(source)] = vec(dy)
	dx
end

function layer_backward!(grad::BidirectionalLSTM, layer::BidirectionalLSTM, saved, dy::Array{Float32, 4}, first_layer::Bool)
	rows, shape = saved
	if layer.vertical
		dx = lstm_backward!(grad, layer, shape[3], rows, permutedims(dy, (2, 1, 3, 4)))
		return permutedims(dx, (2, 1, 3, 4))
	end
	dx = lstm_backward!(grad, layer, shape[3], rows, dy)
	size(dx, 1) == shape[1] && return dx
	# the padding of the line, which the LSTM did not read, has no gradient
	padded = zeros(Float32, shape)
	padded[1:size(dx, 1), :, :, :] = dx
	padded
end

function layer_backward!(grad::Linear, layer::Linear, x, dy::Array{Float32, 4}, first_layer::Bool)
	width, height, channels, batch = size(x)
	inputs = reshape(permutedims(x, (3, 1, 2, 4)), channels, :)
	doutputs = reshape(permutedims(dy, (3, 1, 2, 4)), size(layer.weight, 1), :)
	LinearAlgebra.mul!(grad.weight, doutputs, transpose(inputs), 1f0, 1f0)
	grad.bias .+= vec(sum(doutputs; dims = 2))
	permutedims(reshape(transpose(layer.weight) * doutputs, channels, width, height, batch), (2, 3, 1, 4))
end

"""
The CTC loss of the line `x` of `len` columns (padded) with the labels `target`, in training with the dropout of
`seed`, and its gradient with respect to `layers`, in the form of `layers`, by the backward pass of each layer, written
by hand: one pass forward and one back, with no automatic differentiation.
"""
function backpropagation(layers::Tuple, x::Array{Float32, 4}, len::Int, seed, target::AbstractVector{Int})
	saved = Vector{Any}(undef, length(layers))
	y = x
	for (k, layer) in enumerate(layers)
		y, len, saved[k] = layer_forward(layer, y, len, seed, k)
	end
	loss, weights = ctc_loss_and_gradient(permutedims(y[1:len, 1, :, 1]), target)
	dy = zeros(Float32, size(y))
	dy[1:len, 1, :, 1] = permutedims(weights)
	grads = Enzyme.make_zero(layers)
	for k in reverse(eachindex(saved))
		dy = layer_backward!(grads[k], layers[k], saved[k], dy, k == 1)
	end
	loss, grads
end
