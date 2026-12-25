# Licences

- **Code:** MIT, see `LICENSE`.
- **Documents in `docs/`:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **`app/model/pawid.onnx`:** fine-tuned from Meta's DINOv2-small (Apache-2.0). It was trained on PetFinder.my
  competition data, whose terms are non-commercial. No competition photos or records are included here.
- **`app/vendor/`:** ONNX Runtime Web, MIT, Microsoft.
- **`app/examples/`:** Wikimedia Commons photos, cropped and resized. Authors and licences are in
  `app/examples/examples.json` and on the app's Photo credits page.
- **Animal outlines used in training:** made with torchvision's DeepLabV3-MobileNetV3. The code is BSD-3-Clause. The project
  states no licence for the weights and says training-data terms may apply. The weights are downloaded, not included.
