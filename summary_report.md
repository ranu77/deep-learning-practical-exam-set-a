# Summary Report — Deep Learning Practical Exam (Set A)

## Five Tasks and Datasets
In this practical exam, I built and executed five standalone mini-projects across core deep learning and computer vision topics:
1. **ANN (Tabular Classification):** Built a Keras `Sequential` neural network (`16 -> 8 -> 1` with ReLU and Sigmoid activations) on the Pima Indians Diabetes dataset (768 patient records, 8 medical features) to classify `Outcome` (`0` = No diabetes, `1` = Diabetes) after imputing impossible zeros with column medians and standardizing features.
2. **OpenCV (Image Preprocessing):** Implemented a preprocessing pipeline over 5 images—resizing to `128x128`, converting to grayscale, applying a `5x5` Gaussian blur, running Canny edge detection (`100, 200`), and drawing a green bounding box around the largest contour—displayed in a `5x5` grid and saved under `outputs/`.
3. **CNN (Image Classification):** Built and trained a `Conv2D` + `MaxPooling2D` + `Flatten` + `Dense` classifier on a 20,000-image training and 4,000-image test slice of CIFAR-10 (`32x32` RGB images across 10 classes).
4. **RNN (Time-Series Sequence Prediction):** Built a `SimpleRNN(50, tanh) -> Dense(1)` model on the Monthly Airline Passengers dataset (144 monthly points from 1949 to 1960) using 12-month windows (`look_back = 12`) and an unshuffled 80/20 chronological split to predict next-month passenger counts.
5. **Transformers (Text Sentiment Inference):** Used the pre-trained and fine-tuned `distilbert-base-uncased-finetuned-sst-2-english` sentiment pipeline without training on 25 custom movie review sentences (10 clearly positive, 10 clearly negative, and 5 neutral/ambiguous including Indian-English phrases) and plotted confidence scores.

## New Concepts Learned
A major takeaway from building all five tasks side by side was matching data representation and architecture to the problem type: handling missing/impossible medical values and scaling for dense layers, using spatial convolutions and pooling for images, preserving chronological order and `(n, 12, 1)` sequence shapes for time series, and leveraging self-attention in a pre-trained Transformer for text sentiment.

## Results Achieved
The ANN achieved binary diabetes classification on the held-out test set and was saved as `ann_diabetes_model.h5`. The OpenCV step generated all `5x5` pipeline panels and saved outputs in `outputs/`. The CNN trained for 10 epochs on the CIFAR-10 subset with accuracy/loss plots, a classification report, and 10 labeled test predictions (`cnn_cifar10_model.h5`). The RNN produced train and test passenger predictions with test RMSE reported (`rnn_airline_model.h5`). Finally, the Transformer classified the 25 custom sentences and visualized sentiment confidence scores.

## Next Steps With More Time and Compute
Given more time and compute, I would train on the full CIFAR-10 dataset with data augmentation and transfer learning, compare `LSTM` against `SimpleRNN` on the airline series, evaluate more Indian-English and code-mixed review examples, and add model performance tracking.
