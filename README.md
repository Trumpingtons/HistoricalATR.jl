# HistoricalATR.jl

Automated text recognition of historical documents in Julia. HistoricalATR reads the models that
[Kraken](https://kraken.re) saves (`.mlmodel`), and does what Kraken 7.2 does with them:

- **Segmentation:** with blla, Kraken's default segmentation model, it finds the text lines and regions of a page
  image, the baseline and outline of each line, and their reading order, and writes them to an ALTO or PAGE file.
- **Recognition:** with a recognition model such as CATMuS Medieval, it cuts out each line along its baseline and
  outline, prepares the line image for the network, runs the network and decodes the text.
- **Training:** it fine-tunes a recognition model on transcribed pages of one's own, as `ketos train -i` does, with the
  gradient of Kraken's loss computed by a backward pass of the network written by hand, and saves the model as a
  `.mlmodel` file that Kraken reads.

It runs in plain Julia, with no Python and no PyTorch. It reads the page layout from ALTO and PAGE files, or finds it
itself.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Trumpingtons/HistoricalATR.jl")
```

## Quick start

```julia
using HistoricalATR

model = load_model(:catmus_medieval)        # downloaded from Zenodo the first time, then kept
page = read_page("folio_12r.xml")           # an ALTO or PAGE file with baselines and line polygons
for p in recognize(model, page)
    println(p.id, ": ", p.text)
end
```

`recognize` reads the lines on Julia's threads; start Julia with `-t auto` to use them all. A model file of your own is
read with `load_model("path/to/model.mlmodel")`.

A page without an ALTO or PAGE file is segmented first:

```julia
segmenter = load_segmenter(:blla)            # Kraken's default segmentation model, downloaded the first time
image = read_image("folio_12r.jpg")
s = segment(segmenter, image; path = "folio_12r.jpg")
write_alto("folio_12r.alto.xml", s)          # the lines and regions, as Kraken writes them (or write_page_xml)
for p in recognize(model, image, s.lines)
    println(p.id, ": ", p.text)
end
```

A model is fine-tuned on transcribed pages, ALTO or PAGE files with the transcription of each line:

```julia
pages = ["folio_1r.xml", "folio_1v.xml", "folio_2r.xml"]
tuned, report = fine_tune(model, pages; validation = ["folio_2v.xml"], resize = :union)
save_model("my_model.mlmodel", tuned)        # read by load_model, and by Kraken
```

`resize = :union` adds a label for each character of the transcriptions the model has none for; `resize = :new` also
removes the labels of the characters the transcriptions do not have; by default such a character is an error. `optimiser` is the rule of each step, any of Optimisers.jl's: by default Kraken's, AdamW at a
learning rate of 0.001; `optimiser = Optimisers.Adam(1e-4)` gives CATMuS Medieval's own optimiser and learning rate.
As in ketos, `learning_rate` sets the rule's learning rate (`--lrate`), `warmup` raises it over a number of steps
(`--warmup`), `schedule = :cosine` lowers it along a cosine from epoch to epoch (`--schedule cosine`, with
`cosine_epochs` and `cosine_minimum`; also `:exponential`, `:step`, `:reduce_on_plateau` and `:one_cycle`, Kraken's
other schedules; or any function of the step, numbered from 1, that gives its learning rate,
such as a schedule of ParameterSchedulers.jl), and `freeze_backbone` trains only the output layer over a number of steps
(`--freeze-backbone`). `batch_size` is the number of lines of each step of training: by default `:auto`, the number of
the computer's cores, so that every core works on a batch when Julia runs a thread on each (`julia -t auto`); a
number gives the same batches on every computer (Kraken's default is 1). The gradient is computed by HistoricalATR's own
backward pass, written by hand for every layer (`backend = NoAutoDiff()`, the default); `backend = AutoEnzyme()`,
or `AutoMooncake()` with Mooncake loaded, computes it by automatic differentiation instead, through
DifferentiationInterface.

## Functions

| Function | What it does |
|---|---|
| `load_model(name)`, `load_model(path)` | A Kraken recognition model, by name (`:catmus_medieval`) or from its `.mlmodel` file |
| `load_segmenter(name)`, `load_segmenter(path)` | A Kraken segmentation model, by name (`:blla`) or from its `.mlmodel` file |
| `segment(segmenter, image)` | The lines and regions of a page image, each line with its baseline and outline, in reading order |
| `write_alto(path, segmentation)` | The lines and regions of a segmentation, written to an ALTO file as Kraken writes it |
| `write_page_xml(path, segmentation)` | The same, written to a PAGE file as Kraken writes it |
| `read_page(path)` | The image and text lines of an ALTO or PAGE file, each with its baseline, polygon and transcription |
| `read_image(path)` | A page image as bytes (bands, width, height) |
| `recognize(model, page)`, `recognize(model, image, lines)` | The text of each line, as `Prediction`s with the line's id, the text and its characters |
| `cut_line(image, baseline, boundary)` | The image of one line, straightened along its baseline |
| `prepare_line(line, height)` | The network's input for a line image |
| `probabilities(model, x)` | The network's output, the probability of each label at each step |
| `decode(model, probs)` | The characters of the greedy CTC decoding, each with its steps and confidence |
| `ctc_loss(model, lines, texts)` | The CTC loss of Kraken's training on a batch of prepared lines and their transcriptions |
| `ctc_gradient(model, lines, texts)` | The same loss, and its gradient with respect to every weight of the network |
| `fine_tune(model, pages)` | The model trained further on the lines of transcribed pages, as `ketos train -i` trains it, and a report of its epochs |
| `save_model(path, model)` | A recognition model written as a Core ML file (`.mlmodel`), as Kraken saves it |

## Recognition, as Kraken reads a line

HistoricalATR follows Kraken 7.2 step by step, and was checked against it on the 7,059 lines of the CMMHWR26 test set
(French, Latin, Spanish, Occitan and Czech):

- **Pages:** `read_page` gives every line the same id, baseline, polygon and transcription as Kraken's `XMLPage`.
- **Line images:** on the 706 lines Kraken's images were saved for, the cut lines and the network inputs are the same
  to the pixel. That holds for straight baselines (rotated) and for bent ones (warped piecewise).
- **Network:** the probabilities agree with PyTorch's to float32 precision.
- **Text:** `recognize` reads the same text as Kraken's `rpred` on all 7,059 lines, including the one line Kraken leaves
  empty.

The line images are cut with Pillow's arithmetic as Pillow is compiled for Apple silicon, which fuses each product and
sum into one rounding. Kraken on a machine whose Pillow does not do this can differ from it by one grey level at a few
pixels on a polygon's edge.

## Segmentation with blla

blla, Kraken's default segmentation model (Kiessling, 2020), finds the text lines and text regions of a page. Its
network reads the page in colour, scaled to 1,800 pixels high: five convolutions (the first two of stride 2), each
followed by a group normalisation of 32 groups, bidirectional LSTMs of 32 units along the width and then the height, a
convolution of 1 by 1, LSTMs along the height and then the width, and four output maps through a sigmoid: the starts
of the lines, their ends, their baselines and the text regions. The maps are scaled back to the page, and `segment`
draws from them what Kraken's `blla.segment` draws:

- **Baselines:** the baseline map through Sato's ridge filter, thresholded at 0.17, thinned to a skeleton, the
  skeleton's end points joined by paths of least cost along it, each path simplified, extended to the end of its blob
  and turned by the maps of starts and ends to run from the start of the line to its end.
- **Regions:** the blobs of the region map above 0.5, traced, joined where they overlap and simplified.
- **Outlines:** around each baseline, the area the line may take, bounded by the page and by the other lines and
  regions, then on each side the seam of least image features through that area.
- **Reading order:** Kraken's order of the lines and regions, in one of its four text directions.

`write_alto` and `write_page_xml` then write the lines and regions as Kraken's serializers lay them out.

`segment` was checked against Kraken 7.2 on the 91 pages of the CMMHWR26 test set: from the page images, it finds the
same 6,924 lines, with the same baselines, outlines, regions and reading order, to the pixel. Its arithmetic is that of
the libraries Kraken calls, as they are compiled for Apple silicon: NumPy, SciPy, scikit-image, Pillow, Shapely with
GEOS 3.13.1 (through LibGEOS.jl) and PyTorch. One of blla's group normalisations comes after an LSTM along the height,
where PyTorch sums in an order that depends on the number of its threads, so `segment` takes that number
(`torch_threads`, 1 by default, as `kraken --threads 1`).

## Fine-tuning

`fine_tune` trains a recognition model further on the lines of transcribed pages, as Kraken 7.2's `ketos train -i`
trains the model it loads, with ketos's defaults:

- **Lines:** the lines of the ALTO or PAGE files that have a transcription, cut and scaled as recognition cuts them,
  with 16 pixels of padding at each end; the texts normalized as the model's own were (NFD for CATMuS Medieval), runs
  of whitespace made single spaces and the ends stripped.
- **New characters:** with `resize = :fail` (the default) a character the model has no label for is an error; with
  `resize = :union`, as `ketos train --resize union`, each such character gets a label after the model's own, and the
  output layer a row of Xavier-uniform weights and a zero bias for it. With `resize = :new`, as `--resize new`, the
  model keeps only its labels of the characters of the training texts, in its order, and the rows of the output layer
  for them; the characters it has none for get a label after them, in the order they first appear in the training
  lines. ketos narrows the alphabet only when a training text has a character the model has no label for; `:new`
  always does. The report lists the characters added and removed.
- **Batches:** the lines shuffled at each epoch, padded with zeros to the widest of the batch for the convolutions, and
  each read only up to its own length by the LSTMs, as PyTorch's packed sequences read it.
- **Augmentation:** with `augment = true`, as `--augment`, each training line is distorted at random before each step,
  as Kraken 7.2's augmentation distorts it: half the lines are left as they are, and the others get up to 3 of its 13
  distortions, each with Kraken's probability and ranges: a warp (an affine map, a perspective, a rotation or an
  elastic warp, sampled by NNlib's `grid_sample` as torchvision samples them), the ink dilated or eroded, show-through
  of the verso, ruled lines, the strokes of the lines above and below, a brightness, a gamma, an uneven light, a
  microfilm's contrast and grain, noise, a slight blur and a small rectangle erased. The draws are Julia's, from `rng`,
  so the distortions are Kraken's in kind, not value for value. The validation lines are not distorted.
- **Loss:** the log-softmax of the output and PyTorch's CTC loss, summed over the lines of the batch, an impossible
  alignment counted as zero (`zero_infinity`), computed in float32 with PyTorch's forward and backward recursions.
- **Gradient:** by the backward pass of each layer, written by hand, backpropagation through time in the LSTMs and
  PyTorch's backward pass of group normalisation, as in CATMuS-Print's models, or by
  reverse-mode automatic differentiation of the network with Enzyme (Moses and Churavy, 2020) or Mooncake; each
  line of a batch on one of Julia's threads. Dropout is as the model specifies it: CATMuS Medieval's drops a tenth of
  the channels, whole, after each convolution and each of its first two LSTMs, as PyTorch's `Dropout2d`, and half of
  the values before its output layer. Its masks come from a seed for each line, so that a step can be repeated.
- **Step:** the gradient clipped to a norm of 1, then a step of the optimiser at a constant learning rate: by default
  AdamW (Loshchilov and Hutter, 2019) at 0.001, with betas of 0.9 and 0.999 and no weight decay, as ketos's defaults
  are, or any other rule of Optimisers.jl (`optimiser`).
- **Warmup, schedule and a frozen backbone:** as Kraken's, all off by default. The warmup sets the learning rate of
  each step after the step before, as Kraken does, so its first step is at the full rate and the next at 1/n, 2/n and
  so on of it. The cosine schedule is PyTorch's cosine annealing, stepped at the end of each epoch once the warmup is
  over, from the learning rate down to 1e-6 over 10 epochs, Kraken's defaults, and up again after them. The exponential and
  step schedules are PyTorch's too, stepped the same way; reduce-on-plateau after each epoch's validation, on its
  character accuracy; 1cycle after every step, over the epochs times the number of training lines, as Kraken counts
  it, with the first beta of AdamW cycled too. While the
  backbone is frozen, the layers before the output layer take no step and the pass back stops at the output layer;
  their optimiser state starts when they first take a step, as PyTorch's does.
- **Epochs:** after each epoch, the character and word accuracies on the validation lines; training stops when the
  character accuracy has not improved for 10 epochs (`lag`), and the model returned is that of the best epoch.

AdamW is Kraken's default optimiser, and `fine_tune` takes it from Optimisers.jl, whose `AdamW` applies PyTorch's
rule: the step of Adam (Kingma and Ba, 2015) and a weight decay that is not scaled by it. Kraken's LSTMs have two
biases for each gate, which always add up, and HistoricalATR keeps their sum; AdamW is given half the sum and its step
counted twice, which is what PyTorch's two steps add up to, and the sum is counted twice in the norm of the gradient
that is clipped. That holds for any rule whose step is a function of the gradient and its state, plus a decay in
proportion to the weight, as Adam's, SGD's with momentum and RMSProp's are. Kraken's other optimisers, Adam, SGD and
RMSprop, are rules of Optimisers.jl too (`Adam`, `Momentum`, `RMSProp`), but only AdamW is checked against PyTorch.

Validation measures what Kraken's measures: the character accuracy, 1 less the character error rate, the edit
distance of the text read from each line's text summed over the lines and divided by the number of characters of the
texts, and the word accuracy, the same of the words. A word accuracy is below 0 when the words to insert, delete or
substitute outnumber the words of the transcriptions, as Kraken's can be. `report` gives both for every epoch.

### Kraken's training and HistoricalATR's

`ketos train -i` loads the model, trains it with PyTorch Lightning, on a GPU when there is one, saves a checkpoint
after each epoch and converts the best one into a model file (safetensors by default, Core ML with
`--weights-format coreml`). `fine_tune` does the same in one function, on the processor's threads, and returns the
best model with a report of its epochs, which `save_model` writes as a Core ML file.

Not ported:

- **Gradient accumulation** (`--accumulate-grad-batches`), which a larger `batch_size` gives too.
- **AdamW with Muon**, which Optimisers.jl does not have.
- **Texts written from right to left**, which Kraken reorders.

### Saving a fine-tuned model

`save_model` writes a recognition model into the Core ML file it was read from, field by field: the weights of each
layer, the number of output labels, the codec, the VGSL specification and Kraken's metadata as they now are. A model
saved unchanged gives that file again, byte for byte. Kraken 7.2 and `load_model` read the file, and so does the Model
step of Pollis's Transcription page.

The model `fine_tune` returns carries Kraken's metadata of a trained model: `metrics`, the validation accuracies of
each epoch up to the best, numbered from 0 (`val_accuracy`, `val_word_accuracy` and `val_metric`, as Kraken records
them); `accuracy` emptied; the image mode of the training lines (`one_channel_mode`); `legacy_polygons` false;
`model_type` `recognition`; and the codec and VGSL specification, which Kraken 7.2 keeps in its metadata too. The
parameters of the model's earlier training (`hyper_params`), with the normalization of its texts, are kept, so that a
model fine-tuned again normalizes its texts as before; ketos leaves them out and leaves `metrics` empty.

### Checks against PyTorch and Kraken

- **Loss and gradient:** on the two lines of a drawn page, as one batch, the loss is 18.6386299 against PyTorch's
  18.6385670, a relative 3.4e-6, and the gradient of every one of CATMuS Medieval's 34 weight tensors agrees with
  PyTorch's to a few millionths of its largest value (3.7e-6 for the median tensor), 3.0e-5 in the first convolution,
  which sums over every pixel of the lines: by the backward pass written by hand and by Enzyme alike.
- **Two steps of AdamW:** on those lines, one after the other, with a weight decay of 0.01: the norms of the gradients
  before clipping, 197.0978 and 350.3734 (350.3733 with Enzyme), against PyTorch's 197.0919 and 350.3677, and the
  change of every weight within 1.2e-4 of the largest change of its tensor (1.5e-4 with Enzyme).
- **Saving:** CATMuS Medieval saved unchanged is its file, byte for byte. Saved with two labels added and every weight
  changed, it is read back with the same layers, codec, specification and metadata, and Kraken 7.2 reads it with the
  same codec, specification and metadata, and reads both lines of the drawn page as HistoricalATR does, its
  probabilities within 1.6e-6 of HistoricalATR's.

The first `ctc_gradient` or `fine_tune` of a session takes about 10 seconds more, while Julia compiles the backward
pass; then the gradient on the two lines of the drawn page takes 0.8 seconds. With Enzyme, the first takes about two
minutes more, while Enzyme compiles the gradient of the network, and then the two lines take 1.2 seconds and a batch of
8 lines about 9 seconds on 8 threads.

## Vignette

[vignette/HistoricalATR.tex](vignette/HistoricalATR.tex) describes the segmenter, recognition and fine-tuning, and how each
was checked against Kraken 7.2 and PyTorch.

## Tests

The tests compare HistoricalATR with values computed by Pillow 13 and Kraken 7.2: polygon masks, Lanczos scaling, ALTO
and PAGE reading, the lines of a small drawn page, cut, prepared and read, the CTC loss of Kraken's training on those
lines, its gradient and two steps of training, blla's network on that page, and the lines, regions and ALTO file
Kraken makes from drawn maps that stand in for the network's. They also save a model unchanged and changed, and read
it back.

## The models

blla is Kraken's default segmentation model, published with Kraken under the Apache 2.0 licence. HistoricalATR downloads
it from Kraken's repository, as Kraken 7.2 ships it, and checks its SHA-256 checksum.

CATMuS Medieval 1.6.2 (Pinche, Clérice and 12 coauthors, 2026, [10.5281/zenodo.21488839](https://doi.org/10.5281/zenodo.21488839))
is a Kraken model trained on Old and Middle French, Latin, Spanish (and other languages of Spain) and Italian. Its
transcriptions are graphematic: abbreviations are not expanded, and each diacritic is a character of its own (NFD). It
is published under the Creative Commons Attribution 4.0 licence. HistoricalATR downloads it from Zenodo and checks its
SHA-256 checksum. It is not bundled with the package.

## Licence

MIT. The models HistoricalATR downloads keep their own licences.
