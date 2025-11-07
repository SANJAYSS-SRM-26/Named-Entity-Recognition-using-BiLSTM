# Named Entity Recognition using BiLSTM

A deep learning-based **Named Entity Recognition (NER)** model built using **Bidirectional LSTM (BiLSTM)** networks to identify entities such as **person names, locations, organizations, and more** from natural language text.  

---

## Overview

Named Entity Recognition (NER) is a core task in Natural Language Processing (NLP) that involves detecting and classifying key entities in text into predefined categories.  
This project leverages the **BiLSTM (Bidirectional Long Short-Term Memory)** model architecture to capture contextual dependencies from both directions in a sentence, improving accuracy and understanding of sequential data.

---

## Features

- Token-level classification using BiLSTM  
- Handles multiple entity types (PER, ORG, LOC, MISC)  
- Visualizes training and validation metrics  
- Custom dataset support (`ner_dataset.csv`)  
- Streamlit-based deployment (`app.py`) for real-time NER inference  
- Modular notebook design (`NER-Model.ipynb` & `NER-Final.ipynb`)

---

## Applications

- Automated document analysis
- Chatbot and virtual assistant intelligence
- News and social media entity extraction
- Medical and legal text analysis
