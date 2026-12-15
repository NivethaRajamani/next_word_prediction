"""Next Word Prediction - modular NLP package (NexText AI assessment NX-NLP-2026-014)."""
import warnings

# Keras notes that the RNN consumes (and does not forward) the padding mask. That is
# exactly what we want: with return_sequences=False nothing downstream needs it.
warnings.filterwarnings("ignore", message=".*was passed an input with a mask attached.*")

__version__ = "1.0.0"
