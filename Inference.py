import joblib

def load_artifacts(model_path="News Topic Classfier.pkl", vectorizer_path="tfidf_vectorizer.pkl"):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_topic(message, model, vectorizer):
    features = vectorizer.transform([message])
    prediction = model.predict(features)[0]
    topics = {
        "1": "World",
        "2": "Sports",
        "3": "Business",
        "4": "Sci/Tech",
    }
    return topics.get(prediction)


def run_inference(model, vectorizer):
    while True:
        user_msg = input("Enter a news headline (or 'b' to quit): ")
        if user_msg.lower() == "b":
            break

        topic = predict_topic(user_msg, model, vectorizer)
        if topic is not None:
            print(f"{user_msg}\n-> {topic}\n")


def main():
    model, vectorizer = load_artifacts()
    run_inference(model, vectorizer)


main()