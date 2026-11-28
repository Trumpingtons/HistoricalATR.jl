"""
	HistoricalATR

Automated text recognition of historical documents in Julia: Kraken's recognition models, such as CATMuS Medieval,
read from the files Kraken saves and computed as Kraken computes them.
"""
module HistoricalATR

import ADTypes
import ColorTypes
import Dates
import DifferentiationInterface
import Downloads
import Enzyme
import EzXML
import FileIO
import FixedPointNumbers
import ImageIO
import JSON
import LibGEOS
import LinearAlgebra
import NNlib
import Optimisers
import Random
import Scratch
import SHA

export Recognizer, Character, load_model, probabilities, decode, transcription, cut_line, prepare_line
export TextLine, Page, Prediction, read_page, read_image, recognize, write_predictions, model_path
export Segmenter, load_segmenter, Segmentation, Region, segment, write_alto, write_page_xml
export ctc_loss, ctc_gradient, fine_tune, save_model
# the gradient of fine_tune and ctc_gradient (`backend`), from ADTypes: HistoricalATR's own backward pass or an
# automatic differentiation
using ADTypes: NoAutoDiff, AutoEnzyme, AutoMooncake
export NoAutoDiff, AutoEnzyme, AutoMooncake

include("protobuf.jl")
include("network.jl")
include("model.jl")
include("download.jl")
include("pillow.jl")
include("filters.jl")
include("segmenter.jl")
include("lines.jl")
include("xml.jl")
include("bidi.jl")
include("recognize.jl")
include("baselines.jl")
include("outlines.jl")
include("regions.jl")
include("gradient.jl")
include("backward.jl")
include("augment.jl")
include("training.jl")
include("save.jl")

end
