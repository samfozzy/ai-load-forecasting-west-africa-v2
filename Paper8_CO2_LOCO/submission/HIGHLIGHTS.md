# HIGHLIGHTS.md

Two formats are provided. Which one you need depends on the journal — see the note at the
bottom.

---

## Highlights (Elsevier format: max 85 characters each, including spaces)

*Required by Energy and AI, Applied Energy and most Elsevier titles. Not used by PLOS.*

- Emissions estimated for countries whose own inventory is withheld by design
- Kaya-guided hybrid beats identical unguided deep network (16.7% vs 20.8% APE)
- Ridge regression outperforms every tree ensemble and unguided deep model
- Country-clustered tests overturn an ensemble gain that looked highly significant
- One extra covariate halves error: data availability, not model capacity, binds

*(Character counts: 76, 81, 76, 82, 81.)*

---

## Plain-language summary (~200 words)

*For PLOS Climate, if an author summary or non-technical summary is requested.*

Every country that signed the Paris Agreement has to report how much carbon dioxide it
emits, but many lower-income countries do not yet have the statistical systems to do so
completely or on time. One proposed fix is to estimate a country's emissions from
information that is easier to collect, such as energy use, income and population. Testing
whether that works is harder than it looks: if a model is trained and tested on the same
country, it can simply memorise that country's history and appear far more accurate than
it really is.

We built a deliberately strict test. For each of 112 countries, we hid that country's
entire emissions record, trained on the others, and asked the model to estimate it from
scratch. We compared thirteen methods, and we tested for statistical significance in a way
that accounts for each country appearing in the data many times over.

Two findings stand out. A simple model that encodes basic accounting arithmetic about
energy and carbon beats every complex neural network we tried. And adding one further
statistic — the share of a country's energy that is low-carbon — roughly halves the error.
The limiting factor is the data countries collect, not the sophistication of the model.

---

## Which journals need what

| Journal | Highlights | Plain-language / author summary | Graphical abstract |
|---|---|---|---|
| PLOS Climate | No | Check current author guidelines | No |
| Carbon Balance and Management | No | No | Optional |
| Environmental Research Letters | No | Yes — a short "significance" statement | Optional |
| Energy and AI (Elsevier) | **Yes** | No | Optional |

I could not check any journal's current author guidelines while preparing this — no web
access — so confirm before submitting. Both formats are supplied so that a switch of
target journal does not require new writing.
