# PawID

Lost-pet photo matching that funds rescues. **[Try the live demo](https://pankaj-rspy.github.io/pawid/)**

Entry for [PetFinder.my - AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good).
See [docs/BRIEF.md](docs/BRIEF.md) for the rules, concept and risks.

To choose the Python environment, put `PYTHON=/path/to/python` in `local.mk`.

```bash
make data       # 3.5 GB; join the competition first
make test
make baseline   # colour-histogram floor on the val split
make gonogo     # pretrained model with and without backgrounds
```

## Web app

`make app` serves it at http://127.0.0.1:8137. It is static: no server code, and matching runs in the browser.
Example photos are openly licensed; see `NOTICE.md` for all licences.
