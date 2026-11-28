# Mooncake as a backend of fine_tune and ctc_gradient (`backend = AutoMooncake()`): the rule of the bidirectional
# LSTM in training, whose gradient is HistoricalATR's backpropagation through time (lstm_backward!), as Enzyme's rule
# gives it, so that Mooncake does not record the operations of its loops; and Mooncake's tangents read in the form of
# the layers.
module HistoricalATRMooncakeExt

import HistoricalATR
using HistoricalATR: BidirectionalLSTM, LSTMDirection, training_lstm, lstm_forward, lstm_backward!
using Mooncake: Mooncake, CoDual, NoRData, MinimalCtx, ReverseMode, primal, tangent

HistoricalATR.as_layers(x, t::Mooncake.Tangent) = HistoricalATR.as_layers(x, t.fields)
HistoricalATR.as_layers(x, ::Mooncake.NoTangent) = HistoricalATR.as_layers(x, nothing)


Mooncake.@is_primitive MinimalCtx ReverseMode Tuple{typeof(training_lstm), BidirectionalLSTM, Array{Float32, 4}}

"""The weights' gradients of a direction of an LSTM, from Mooncake's forward data of it, sharing its arrays."""
direction(d) = LSTMDirection(d.data.input, d.data.recurrent, d.data.bias)

function Mooncake.rrule!!(::CoDual{typeof(training_lstm)}, layer::CoDual{BidirectionalLSTM}, x::CoDual{Array{Float32, 4}})
	y, saved = lstm_forward(primal(layer), primal(x))
	dy = zero(y)
	dlayer = tangent(layer)
	grad = BidirectionalLSTM(direction(dlayer.data.forward), direction(dlayer.data.backward), primal(layer).vertical)
	function training_lstm_pullback(::NoRData)
		tangent(x) .+= lstm_backward!(grad, primal(layer), size(primal(x), 3), saved, dy)
		NoRData(), NoRData(), NoRData()
	end
	CoDual(y, dy), training_lstm_pullback
end

end
