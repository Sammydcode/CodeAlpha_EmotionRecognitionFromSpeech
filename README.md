# Speech Emotion Recognition

A deep learning model that listens to a short voice clip and predicts the speaker's emotion. It is built with PyTorch (a CNN + bidirectional LSTM) and comes with a Streamlit web app where you can upload a `.wav` file or record your voice and see the prediction.

**Live demo:** [Try the app](https://codealphaemotionrecognitionfromspeech-sammyreels.streamlit.app/)

## What it does

Give the app a voice clip of about 3 seconds. It returns:

- the predicted emotion: `angry`, `calm`, `disgust`, `fearful`, `happy`, `neutral`, `sad` or `surprised`
- how confident the model is in each emotion

## How it works

**1. Preparing the audio** (same steps in training and in the app)

1. Load the clip at 16,000 samples per second.
2. Trim the silence at the start and end.
3. Cut or pad the clip to exactly 3 seconds.
4. Scale the volume so the loudest point is 1.
5. Extract 40 MFCCs (a compact description of how the sound is shaped) and 40 delta features (how fast those MFCCs change), giving an input of 80 rows by 301 time steps.
6. Standardise the numbers with the mean and standard deviation of the training set (`mfcc_mean_3.npy`, `mfcc_std_3.npy`).

**2. The model** (`EmotionNet`)

- Two 1D convolution blocks (kernel size 5, batch normalisation, ReLU, max pooling) that pick up short sound patterns.
- A bidirectional LSTM (hidden size 128) that reads the clip forwards and backwards.
- The LSTM output is averaged over time, passed through dropout (0.5), then a linear layer gives one score per emotion.

**3. Training**

- The data is split **by speaker**: training actors 1 to 16, validation actors 17 to 20, test actors 21 to 24. The model is always tested on voices it has never heard, which is harder than a random split but more honest.
- Best epoch chosen by validation loss, with early stopping.

## Results

Evaluated on the test actors (voices the model never saw during training):

| Metric | Score |
| --- | --- |
| Accuracy | ~0.48 |
| Macro F1 | ~0.45 |
| Random guessing (8 emotions) | 0.125 |

Neutral, sad and fearful are the hardest emotions for the model, and fearful is often mistaken for happy.

### What I tried

Tuning was done one change at a time and judged on the validation set:

- More convolution layers, and different kernel sizes and dropout values: no gain over the final design.
- 2D convolutions on the MFCC "image": slower and not better than 1D.
- Noise augmentation and per-clip normalisation: lowered the score.
- Adding delta features: a small gain in accuracy, so they were kept.

## Limitations

- The training data is small, and the speech is acted in a studio, so the model can struggle with real microphones and background noise.
- The model only listens to how the voice sounds, not to the words.
- Predictions are a guess, not a diagnosis. Please do not use this to make decisions about people.

## Run it yourself

```bash
git clone https://github.com/Sammydcode/CodeAlpha_EmotionRecognitionFromSpeech.git
cd CodeAlpha_EmotionRecognitionFromSpeech
pip install -r requirements.txt
streamlit run app.py
```

If you have no GPU, install the lighter CPU version of PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then open the link Streamlit prints in the terminal (usually `http://localhost:8501`).

## Files

| File | What it is |
| --- | --- |
| `app.py` | The Streamlit app: audio preparation, model loading and prediction |
| `model.py` | The `EmotionNet` model class |
| `emotion_model_v3.pt` | Final trained weights used by the app (v1 and v2 are earlier versions; v4 will use a pretrained model) |
| `label_classes.json` | Emotion names, in the order the model uses |
| `mfcc_mean_3.npy`, `mfcc_std_3.npy` | Training mean and standard deviation for scaling the features |
| `CodeAlpha_EmotionRecognitionFromSpeech.ipynb` | The full training notebook |
| `requirements.txt` | Python packages needed |

## Roadmap

- Version 4: use a pretrained speech model (such as wav2vec2 or HuBERT) as the feature extractor.
- A FastAPI endpoint so other programs can call the model.
- Deploy the app online.

## Dataset and credits

Trained on the RAVDESS dataset (Ryerson Audio-Visual Database of Emotional Speech and Song). The audio is not included in this repo.

Livingstone SR, Russo FA (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). PLoS ONE 13(5): e0196391.

## Author

Samuel Amadasun ([@Sammydcode](https://github.com/Sammydcode))
