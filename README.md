# LeafVision

[Русская версия](README.RU.md)

I trained two PyTorch models to recognize 38 plant and disease classes in PlantVillage. ResNet18 got 98.36% of the test photos right. When I replaced the background with solid black, its accuracy dropped to 10.21%.

## How much does the background matter?

I started looking into this when I noticed that Grad-CAM often highlighted the space around the leaf, even when my small CNN got the answer right.

To test it, I kept the leaf pixels in place and changed the background. Then I fine-tuned both models with random background changes and repeated the experiment. Each column shows accuracy on the same 10,449 test photos with usable leaf masks.

| Model | Original | Black | Random color |
| --- | ---: | ---: | ---: |
| LeafCNN | 93.61% | 6.19% | 8.88% |
| LeafCNN after fine-tuning | 90.68% | 77.70% | 65.64% |
| ResNet18 | 98.36% | 10.21% | 11.47% |
| ResNet18 after fine-tuning | 97.24% | 94.55% | 92.79% |

I picked the fine-tuned ResNet18 as the default. It lost just over one percentage point on the original photos and held up much better when the background changed. I haven't tested how well that carries over to photos taken in the field.

[Experiment notebook](experiment.ipynb) · [Full results and Grad-CAM examples](reports/README.md)

## Run locally

With Docker running, run this from the project root.

```sh
docker compose up --build
```

Open [localhost:8080](http://localhost:8080), pick a sample leaf or upload a photo, and choose **Compare** to see both fine-tuned models side by side. The app shows each model’s top three predictions and a Grad-CAM overlay for its first choice.

The React frontend talks to a FastAPI backend. Both [model weights](models/) are included, so you can try the app without downloading PlantVillage.
