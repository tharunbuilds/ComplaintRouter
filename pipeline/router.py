"""The one interface every model sits behind:  route(complaint) -> {choice, probabilities, confidence}."""
import re, numpy as np

def clean(text: str) -> str:
    return re.sub(r"X{2,}", " ", text)  # CFPB redaction tokens carry no signal

def prep(text: str) -> str:
    return clean(text).lower()

def softmax(z):
    z = z - z.max(axis=1, keepdims=True); e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

class LinearRouter:
    """TF-IDF features, a linear classifier, and a temperature fitted on a later calibration slice."""
    def __init__(self, vectorizer, clf, classes, temperature=1.0):
        self.vec, self.clf, self.classes, self.T = vectorizer, clf, list(classes), temperature
        # A fitted LogisticRegression can hold non-contiguous weights, which scipy then copies on every call (about 2 ms).
        clf.coef_ = np.asfortranarray(clf.coef_)

    def probabilities(self, texts):
        logits = self.clf.decision_function(self.vec.transform([clean(t) for t in texts]))
        return softmax(logits / self.T)

    def route(self, complaint: str) -> dict:
        p = self.probabilities([complaint])[0]
        return {"choice": self.classes[int(p.argmax())],
                "probabilities": dict(zip(self.classes, map(float, p))),
                "confidence": float(p.max())}
