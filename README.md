# HistoricalATR.jl

Automated text recognition of historical documents in Julia, with the models of [Kraken](https://kraken.re), without
Python. HistoricalATR does what Kraken 7.2 does:

- **Segmentation:** with blla, it finds the text lines and regions of a page image and writes them to an ALTO or PAGE
  file.
- **Recognition:** with a model such as CATMuS Medieval, read from either of Kraken's formats, it reads the text
  of each line.
- **Fine-tuning:** it trains a recognition model further on transcribed pages, as `ketos train -i` does, and saves it
  as a `.safetensors` or `.mlmodel` file that Kraken reads.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Trumpingtons/HistoricalATR.jl")
```

## Quick start

```julia
using HistoricalATR

segmenter = load_segmenter(:blla)            # downloaded the first time, then kept
image = read_image("folio_12r.jpg")
s = segment(segmenter, image; path = "folio_12r.jpg")
write_alto("folio_12r.alto.xml", s)

model = load_model(:catmus_medieval)         # downloaded from Zenodo the first time, then kept
for p in recognize(model, image, s.lines)
    println(p.id, ": ", p.text)
end

tuned, report = fine_tune(model, ["folio_1r.xml", "folio_1v.xml"]; validation = ["folio_2r.xml"])
save_model("my_model.mlmodel", tuned)
```

Start Julia with `-t auto` to read and train on every core.

## Documentation

The [vignette](vignette/HistoricalATR.tex) describes each function, the options of fine-tuning and how each step was
checked against Kraken 7.2 and PyTorch.

## Licence

MIT, except the files ported from Kraken 7.2 (Apache 2.0), the code following Pillow, SciPy, scikit-image, PyTorch and
torchvision (MIT-CMU and BSD), and `src/bidi_data.jl`, Unicode data under the Unicode
License: see [NOTICE.md](NOTICE.md). blla (Apache 2.0) and CATMuS Medieval (CC BY 4.0) are downloaded, not bundled.
