# Emotion Recognition from Speech (CodeAlpha Internship)

A deep learning model that listens to a short speech clip and predicts the emotion in the voice (angry, calm, disgust, fearful, happy, neutral, sad, surprised).

**Approach:** speech signal processing (MFCC features) + a CNN + BiLSTM model built in PyTorch, trained and evaluated on RAVDESS with a speaker-independent split.

**Author:** Samuel Amadasun

---

## Results

Evaluated on 4 actors (21 to 24) that the model never saw during training or validation.

| Version | What changed | Test accuracy | Test macro F1 |
| --- | --- | --- | --- |
| v1 | Baseline model (dropout 0.3) | 0.3875 | 0.3649 |
| v2 | Dropout 0.5, weight decay 1e-4 in Adam, class weights in the loss | 0.4583 | 0.4493 |

Random guessing among 8 emotions would give about 0.125, so the model has learned real patterns from voices it never heard. It is still a modest score, and the limits section below explains why.

> Earlier tuning runs that were not restarted from a freshly initialized model were discarded, because their scores were not comparable. Only runs that started from a new model are reported here.

### Per-emotion results (v2, test set)

| Emotion | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| angry | 0.65 | 0.47 | 0.55 | 32 |
| calm | 0.85 | 0.53 | 0.65 | 32 |
| disgust | 0.50 | 0.38 | 0.43 | 32 |
| fearful | 0.36 | 0.16 | 0.22 | 32 |
| happy | 0.21 | 0.34 | 0.26 | 32 |
| neutral | 0.30 | 0.75 | 0.43 | 16 |
| sad | 0.73 | 0.25 | 0.37 | 32 |
| surprised | 0.55 | 0.94 | 0.69 | 32 |

Neutral has half as many clips as the other emotions in RAVDESS (it has no "strong" intensity version).

### What the confusion matrix shows (v2)

- **Surprised is the easiest emotion** (30 of 32 correct), but it is also predicted for many clips of other emotions (25 wrong guesses), so its precision is only 0.55.
- **Fearful is the hardest** (5 of 32 correct). Half of the fearful clips (16) were called happy.
- **Happy acts as a catch-all.** The model predicted happy 53 times and was right 11 times.
- **Calm and neutral are mixed up.** 9 calm clips were predicted as neutral.
- **Neutral recovered after adding class weights.** In v1 the model never predicted neutral; in v2 it catches 12 of 16 neutral clips, but it also over-predicts neutral (40 predictions, 12 correct), mostly for calm, sad and happy clips.
- **Sad is often missed** (8 of 32 correct), and is spread across neutral, disgust and happy.

---

## Dataset

**RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song), speech-only audio.

- File used: `Audio_Speech_Actors_01-24.zip` (1,440 clips, 24 actors, 8 emotions)
- Source: https://zenodo.org/record/1188976
- License: CC BY-NC-SA 4.0 (credit required, non-commercial use only)

The dataset is **not included** in this repository. Please download it from the link above.

**Citation:**
Livingstone SR, Russo FA (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English.* PLoS ONE 13(5): e0196391. https://doi.org/10.1371/journal.pone.0196391

The emotion label and the actor number of each clip are read from its file name (for example `03-01-06-01-02-01-12.wav`: the 3rd part is the emotion, the 7th part is the actor).

---

## Method

1. **Preprocessing:** resample to 16 kHz, trim silence from the start and end, cut or zero-pad every clip to exactly 3 seconds (48,000 samples), and normalize the volume so the loudest point is 1.
2. **Features:** 40 MFCCs per frame, using a 25 ms window (`n_fft=400`) with a 10 ms hop (`hop_length=160`). Each clip becomes a 40 × 301 grid.
3. **Split by actor** (so the model cannot memorize voices):
   - Train: actors 1 to 16 (960 clips)
   - Validation: actors 17 to 20 (240 clips)
   - Test: actors 21 to 24 (240 clips)
4. **Scaling:** each of the 40 MFCC rows is standardized (subtract the mean, divide by the standard deviation), using the **training set only**. The saved `mfcc_mean.npy` and `mfcc_std.npy` must be used for any new audio.
5. **Model (`EmotionNet`):**
   - Two Conv1d blocks (40 → 64 → 128 channels, kernel 5, BatchNorm, ReLU, MaxPool)
   - Bidirectional LSTM (128 hidden units)
   - Average over time, dropout, and a linear layer with 8 outputs
6. **Training:** Adam optimizer (learning rate 1e-3), cross-entropy loss, batch size 32, early stopping on validation loss (patience 8, maximum 60 epochs), random seed 42. The best epoch (by validation loss) is the one kept.
7. **v2 changes:** dropout raised from 0.3 to 0.5, weight decay 1e-4 added to Adam, and class weights added to the loss because neutral has half as many training clips as the other emotions.

---

## Repository contents

| File | Purpose |
| --- | --- |
| `CodeAlpha_EmotionRecognitionFromSpeech.ipynb` | The full pipeline: loading, preprocessing, features, split, model, training, evaluation and a prediction demo |
| `emotion_model_v1.pt` | Saved weights of the baseline model |
| `emotion_model_v2.pt` | Saved weights of the tuned model (final) |
| `label_classes.json` | The emotion names, in the order of the model's outputs |
| `mfcc_mean.npy`, `mfcc_std.npy` | The training mean and standard deviation used for scaling |
| `requirements.txt` | Python packages needed |

---

## How to run

**On your own computer**

1. Download `Audio_Speech_Actors_01-24.zip` from the Zenodo link above and put it in the same folder as the notebook (do not unzip it; the notebook does that).
2. Install the packages: `pip install -r requirements.txt`
3. Open the notebook and run all cells from top to bottom. A GPU is used automatically if one is available.

**On Google Colab**

1. Put the project folder in your Google Drive, with the zip beside the notebook.
2. In the first cell, change the folder path in `os.chdir(...)` to your own Drive folder.
3. Select a GPU runtime and run all cells.

**Using a saved model**

```python
model = EmotionNet().to(device)
model.load_state_dict(torch.load("emotion_model_v2.pt", map_location=device))
model.eval()
```

The notebook contains a `predict_emotion(path)` function that applies the same preprocessing, MFCC extraction and scaling to a new audio file and returns the predicted emotion with the probability of each emotion.

---

## Limitations

- **Small dataset:** training used only 960 clips from 16 actors, so the model overfits (it scores much higher on voices it trained on than on new voices).
- **Small test set:** the test set has only 4 actors, so a difference of a few points between versions can be noise.
- **Test set used more than once:** the test scores of more than one run were seen while tuning, so the final score may be slightly optimistic.
- **Acted emotions:** RAVDESS has actors performing emotions in North American English, so results may not carry over to natural speech or other languages and accents.
- **Class imbalance:** neutral has half as many clips as the other emotions.
- **Scope:** no data augmentation, no pretrained model, and no user interface yet.

## Next steps

- Data augmentation on the training clips (noise, small pitch shifts)
- A comparison with a pretrained speech model (for example wav2vec2)
- Testing on more datasets and speakers (for example TESS and EMO-DB)
- A simple web interface for recording or uploading a voice

---

## Acknowledgements

- RAVDESS by Steven R. Livingstone and Frank A. Russo (see the citation above)
- Built as part of the CodeAlpha machine learning internship
