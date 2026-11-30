# HistoricalATR.jl

Automated text recognition of historical documents in Julia, with the models of [Kraken](https://kraken.re), without
Python. HistoricalATR does what Kraken 7.2 does:

- **Segmentation:** with Kraken's default segmentation model, it finds a page image's text lines and regions and writes them to an ALTO or PAGE
  file.
- **Recognition:** with a Kraken model, such as CATMuS Medieval for manuscripts or CATMuS-Print for printed
  books, it reads each line's text.
- **Ground truth:** it cuts a transcription without line breaks into a page's lines, for its ALTO or PAGE file.
- **Evaluation:** it measures the text read against a ground truth, by its character and word error rates.
- **Fine-tuning:** it trains a recognition model further on transcribed pages, as `ketos train -i` does, and saves it
  for Kraken.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Trumpingtons/HistoricalATR.jl")
```

## Quick start

```julia
using HistoricalATR

segmenter = load_segmenter(:default_segmentation)  # downloaded the first time, then kept
image = read_image("folio_12r.jpg")
s = segment(segmenter, image; path = "folio_12r.jpg")
write_alto("folio_12r.alto.xml", s)

model = load_model(:catmus_medieval)
for p in recognize(model, image, s.lines)
    println(p.id, ": ", p.text)
end

aligned = align_text(model, image, s.lines, read("folio_12r.txt", String))
write_texts("folio_12r.alto.xml", "folio_12r.gt.xml", aligned)

tuned, report = fine_tune(model, ["folio_12r.gt.xml", "folio_1v.xml"]; validation = ["folio_2r.xml"])
save_model("my_model.mlmodel", tuned)
```

Start Julia with `-t auto` to use every core.

## Documentation

The [vignette](vignette/HistoricalATR.tex) describes each function and its checks against Kraken 7.2 and PyTorch.

## Licence

MIT, except the files ported from Kraken 7.2 (Apache 2.0), the code following Pillow, SciPy, scikit-image, PyTorch and
torchvision (MIT-CMU and BSD), and `src/bidi_data.jl`, Unicode data under the Unicode
License: see [NOTICE.md](NOTICE.md). Kraken's default segmentation model (Apache 2.0) and CATMuS Medieval (CC BY 4.0) are downloaded, not bundled.
