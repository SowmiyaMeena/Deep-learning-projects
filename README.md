# Deep-learning-projects
End-to-end DL projects using TensorFlow and PyTorch: LSTM-based sentiment analysis (IMDb), ResNet on MNIST, and audio transcription with BiLSTM + CTC (LibriSpeech).

## Project1: Sentiment Analysis using LSTM

### Overview
Built a sentiment analysis pipeline using the IMDb dataset to classify movie reviews as Positive or Negative using an LSTM model from scratch with TensorFlow.

### Features
- Custom LSTM model built from scratch
- Streamlit app for real-time sentiment scoring
- Achieved validation accuracy of **86.61%**
- Clean modular code structure

### Inference Samples
Input: I really enjoyed the movie, it was fantastic!
Prediction: Positive (Confidence: 0.944)

## Project2: Image Classification with ResNet18 on MNIST

### Overview
Implemented a modified ResNet18 to classify handwritten digits using the MNIST dataset. Focused on quick prototyping using a small subset.

### Highlights
- Modified ResNet18 for 1-channel grayscale input
- Achieved good accuracy on 1K training samples and 200 test samples
- Inference pipeline predicts digits from manually drawn or downloaded images

### Next Steps
- Train with full dataset for better performance
- Add augmentation and regularization techniques

## Project3: Audio-to-Text Transcription using BiLSTM + CTC

### Overview
Developed a basic ASR (Automatic Speech Recognition) pipeline using the LibriSpeech 'clean' dataset. Utilized MFCC features and a BiLSTM architecture with CTC loss.

### Pipeline
- Audio preprocessing with MFCC extraction
- Tokenization and padding for CTC loss
- Greedy decoding to generate transcripts

### Results
- Training pipeline works correctly, though output is noisy
- Demonstrated transcription from LibriSpeech samples

### Challenges
- Lack of language model impacts transcription quality
- Greedy decoder struggles with repeated characters

### Future Work
- Integrate a language model (e.g., KenLM)
- Switch to advanced feature extractors like Wav2Vec2



