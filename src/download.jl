# The published models Seshat reads by name, downloaded once into a scratch space and checked against their
# SHA-256 checksums.

"""
A published model: where it is downloaded from, its file name and its SHA-256 checksum; and where it comes from, which
its file does not say: its label, the languages and the collection of transcribed lines it was trained on, and the keys
of the works that describe it, in the Pollis library of references.
"""
struct PublishedModel
	url::String
	file::String
	sha256::String
	label::String
	languages::String
	training_data::String
	references::Vector{String}
end

const MODELS = Dict(
	# CATMuS Medieval 1.6.2 (Zenodo 10.5281/zenodo.21488839, CC BY 4.0), whose file keeps the name of 1.6.0's weights
	:catmus_medieval => PublishedModel(
		"https://zenodo.org/api/records/21488839/files/catmus-medieval-1.6.0.mlmodel/content",
		"catmus-medieval-1.6.0.mlmodel",
		"227d10f15a936c2492105b7796a6152647c742f248af117856f417008eadbc9c",
		"catmus-medieval-1.6.2", "Old and Middle French, Latin, Spanish and other languages of Spain, Italian",
		"CATMuS Medieval", ["CPVCC...2024a"]),
	# The default segmentation model, as Kraken 7.2 ships it, the file blla.mlmodel (Apache 2.0)
	:default_segmentation => PublishedModel(
		"https://raw.githubusercontent.com/mittagessen/kraken/7.2/kraken/blla.mlmodel",
		"blla.mlmodel",
		"a3ccc7309fe8df62d1cbd372706edc73db6a2a32806e3758522ed8528a734073",
		"default-segmentation", "", "", ["Kie2020a"]),
)

# Earlier names of the published models, which still load them
const MODEL_ALIASES = Dict(:blla => :default_segmentation, :kraken_default => :default_segmentation)

"""
	model_path(name::Symbol) -> String

The path of the published model `name` (`:catmus_medieval` or `:default_segmentation`, also loaded by its earlier names
`:blla` and `:kraken_default`), downloaded the first time it is asked for into Seshat's scratch space and checked against its SHA-256
checksum.
"""
function model_path(name::Symbol)
	name = get(MODEL_ALIASES, name, name)
	haskey(MODELS, name) || throw(ArgumentError("Seshat has no model named $(name); it has $(join(sort!(collect(keys(MODELS))), ", "))."))
	model = MODELS[name]
	path = joinpath(Scratch.@get_scratch!("models"), model.file)
	isfile(path) && return path
	partial = path * ".part"
	Downloads.download(model.url, partial)
	sum = bytes2hex(open(SHA.sha256, partial))
	if sum != model.sha256
		rm(partial; force = true)
		error("The download of $(model.file) has the SHA-256 checksum $(sum), not $(model.sha256).")
	end
	mv(partial, path; force = true)
	path
end

"""
	load_model(name::Symbol) -> LineRecognizer

The published model `name` (`:catmus_medieval`), downloaded the first time.
"""
load_model(name::Symbol) = load_model(model_path(name))

"""
	load_segmenter(name::Symbol) -> BaselineSegmenter

The published segmentation model `name` (`:default_segmentation`, the default segmentation model), downloaded the first
time.
"""
load_segmenter(name::Symbol) = load_segmenter(model_path(name))
