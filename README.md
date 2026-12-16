# Smart Recycling Sorter

A small web app that looks at a photo of one waste item and predicts its material: cardboard, food organics, glass, metal, miscellaneous trash, paper, plastic, textile trash or vegetation. It shows the confidence for all nine.

**Live app:** https://smart-recycling-sorter.onrender.com (free hosting, so the first visit can be slow)

The model is a ResNet-18 pretrained on ImageNet, with its last block fine-tuned on the [RealWaste](https://doi.org/10.24432/C5SS4G) dataset. It was made by Boja Pranith (student ID A00095177) for a Deep Learning Applications module.

## Run it

Windows, Python 3.11 or newer:

```
git clone https://github.com/bojapranith51-crypto/smart-recycling-sorter.git
cd smart-recycling-sorter
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000. On Mac or Linux, use `source venv/bin/activate` for the fourth line.

## Test it

```
python tests/evidence.py
```

This checks that the app gives the same probabilities as the notebook, tries the photos in `samples/unseen`, sends seven invalid inputs and measures the time for one prediction.

The unseen photos used in the report came from the web and are not in this repository, because I do not own them. Put at least three photos of your own in `samples/unseen` before you run the tests.

## What is where

| Path | What it does |
|---|---|
| `notebook/` | Trains the model and writes the files in `artifacts/` |
| `artifacts/` | The model, the class names and the preprocessing settings |
| `classifier.py` | Opens a photo, prepares it and runs the model |
| `app.py` | The web pages and the JSON route `/api/sort` |
| `templates/`, `static/` | HTML, CSS and a little JavaScript |
| `tests/evidence.py` | The tests |
| `render.yaml` | Settings for hosting on Render |

## Limits

This is a student project and it makes mistakes. The training photos were taken at a landfill site, so photos from a home can look different. It always picks one of nine materials, even if the photo is not waste. Follow your local council's rules, and do not use it for batteries, chemicals, needles or medical waste. Uploaded photos are not saved.

## Credits

Single, S., Iranmanesh, S. and Raad, R. (2023). RealWaste. UCI Machine Learning Repository. https://doi.org/10.24432/C5SS4G. Licensed under CC BY 4.0. The photos in `samples/parity` come from this dataset.

The Overpass font is used under the SIL Open Font License (`static/fonts/OFL.txt`).
