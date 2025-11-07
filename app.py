import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import spacy
from spacy import displacy
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import pickle
import warnings
import PyPDF2
import io
from typing import List, Tuple
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="🧠 Named Entity Recognition (NER) Explorer",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .entity-tag {
        display: inline-block;
        padding: 0.2rem 0.5rem;
        margin: 0.1rem;
        border-radius: 5px;
        font-size: 0.8rem;
        font-weight: bold;
    }
    .B-geo { background-color: #ff6b6b; color: white; }
    .I-geo { background-color: #ff6b6b; color: white; }
    .B-per { background-color: #4ecdc4; color: white; }
    .I-per { background-color: #4ecdc4; color: white; }
    .B-org { background-color: #45b7d1; color: white; }
    .I-org { background-color: #45b7d1; color: white; }
    .B-tim { background-color: #96ceb4; color: white; }
    .I-tim { background-color: #96ceb4; color: white; }
    .B-gpe { background-color: #feca57; color: white; }
    .I-gpe { background-color: #feca57; color: white; }
    .B-art { background-color: #ff9ff3; color: white; }
    .I-art { background-color: #ff9ff3; color: white; }
    .B-eve { background-color: #54a0ff; color: white; }
    .I-eve { background-color: #54a0ff; color: white; }
    .B-nat { background-color: #5f27cd; color: white; }
    .I-nat { background-color: #5f27cd; color: white; }
    .O { background-color: #ddd; color: #333; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_ner_model():
    """Load the trained NER model"""
    try:
        model = load_model('bilstm_lstm_model.h5')
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

@st.cache_resource
def load_spacy_model():
    """Load spaCy model for comparison"""
    try:
        nlp = spacy.load('en_core_web_sm')
        return nlp
    except Exception as e:
        st.warning(f"spaCy model not found. Please install with: python -m spacy download en_core_web_sm")
        return None

@st.cache_data
def load_mappings():
    """Load token and tag mappings"""
    try:
        # Load the dataset to recreate mappings
        data = pd.read_csv('ner_dataset.csv', encoding='unicode_escape')
        
        # Create token and tag mappings
        def get_dict_map(data, token_or_tag):
            vocab = list(set(data[token_or_tag].to_list()))
            tok2idx = {tok: idx for idx, tok in enumerate(vocab)}
            idx2tok = {idx: tok for idx, tok in enumerate(vocab)}
            return tok2idx, idx2tok

        token2idx, idx2token = get_dict_map(data, 'Word')
        tag2idx, idx2tag = get_dict_map(data, 'Tag')
        
        # Calculate maxlen by grouping sentences
        data_fillna = data.ffill(axis=0)
        data_group = data_fillna.groupby(['Sentence #'], as_index=False)[['Word', 'Tag']].agg(lambda x: list(x))
        maxlen = max([len(s) for s in data_group['Word']]) if len(data_group) > 0 else 50
        
        # Debug information
        st.sidebar.info(f"Loaded {len(token2idx)} tokens, {len(tag2idx)} tags, maxlen: {maxlen}")
        
        return token2idx, idx2tag, maxlen
    except Exception as e:
        st.error(f"Error loading mappings: {e}")
        return {}, {}, 50

def preprocess_text(text, token2idx, maxlen):
    """Preprocess text for NER prediction"""
    words = text.split()
    # Use a default index for unknown words (last index in vocabulary)
    default_idx = len(token2idx) - 1 if token2idx else 0
    word_indices = [token2idx.get(word, default_idx) for word in words]
    padded_sequence = pad_sequences([word_indices], maxlen=maxlen, padding='post', value=default_idx)
    return padded_sequence, words

def predict_ner(text, model, token2idx, idx2tag, maxlen):
    """Predict NER tags for given text"""
    try:
        if not token2idx or not idx2tag:
            st.warning("Token or tag mappings not loaded properly")
            return []
            
        padded_sequence, words = preprocess_text(text, token2idx, maxlen)
        predictions = model.predict(padded_sequence, verbose=0)
        pred_indices = np.argmax(predictions, axis=-1)[0]
        ner_tags = [idx2tag.get(idx, 'O') for idx in pred_indices[:len(words)]]
        return list(zip(words, ner_tags))
    except Exception as e:
        st.error(f"Error in prediction: {e}")
        return []

def visualize_entities(ner_results):
    """Create interactive visualization of entities"""
    if not ner_results:
        return None
    
    # Count entity types
    entity_counts = Counter([tag for _, tag in ner_results if tag != 'O'])
    
    if not entity_counts:
        return None
    
    # Create pie chart
    fig = px.pie(
        values=list(entity_counts.values()),
        names=list(entity_counts.keys()),
        title="Entity Distribution",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig

def create_entity_visualization(ner_results):
    """Create HTML visualization of entities"""
    if not ner_results:
        return ""
    
    html = "<div style='line-height: 2; font-size: 1.1rem;'>"
    for word, tag in ner_results:
        if tag != 'O':
            html += f"<span class='entity-tag {tag}'>{word}</span> "
        else:
            html += f"<span>{word}</span> "
    html += "</div>"
    return html

def compare_with_spacy(text, ner_results, spacy_nlp):
    """Compare with spaCy NER"""
    if not spacy_nlp:
        return None
    
    doc = spacy_nlp(text)
    spacy_entities = [(ent.text, ent.label_) for ent in doc.ents]
    
    # Create comparison data
    comparison_data = []
    
    # Our model results
    our_entities = [(word, tag) for word, tag in ner_results if tag != 'O']
    comparison_data.append({
        'Model': 'Our BiLSTM-LSTM',
        'Entities': len(our_entities),
        'Unique_Types': len(set([tag for _, tag in our_entities]))
    })
    
    # spaCy results
    comparison_data.append({
        'Model': 'spaCy',
        'Entities': len(spacy_entities),
        'Unique_Types': len(set([label for _, label in spacy_entities]))
    })
    
    return pd.DataFrame(comparison_data), spacy_entities

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from uploaded PDF file"""
    try:
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        st.error(f"Error extracting text from PDF: {e}")
        return ""

def perform_spacy_ner(text: str, spacy_nlp) -> List[Tuple[str, str]]:
    """Perform NER on text using spaCy"""
    if not spacy_nlp or not text:
        return []
    
    doc = spacy_nlp(text)
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    return entities

def summarize_text(text: str, spacy_nlp, num_sentences: int = 3) -> str:
    """Extractive text summarization using spaCy"""
    if not spacy_nlp or not text:
        return ""
    
    doc = spacy_nlp(text)
    sentences = [sent.text for sent in doc.sents]
    
    if len(sentences) <= num_sentences:
        return " ".join(sentences)
    
    # Calculate sentence scores based on word frequency
    word_freq = {}
    for token in doc:
        if not token.is_stop and not token.is_punct and not token.is_space:
            word = token.text.lower()
            word_freq[word] = word_freq.get(word, 0) + 1
    
    # Calculate sentence scores
    sentence_scores = {}
    for sent in doc.sents:
        score = 0
        for token in sent:
            if not token.is_stop and not token.is_punct and not token.is_space:
                word = token.text.lower()
                score += word_freq.get(word, 0)
        sentence_scores[sent.text] = score
    
    # Get top N sentences
    sorted_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)
    top_sentences = [sent[0] for sent in sorted_sentences[:num_sentences]]
    
    # Maintain original order
    summary_sentences = [s for s in sentences if s in top_sentences]
    # If we need more sentences, add from sorted list
    while len(summary_sentences) < num_sentences and len(summary_sentences) < len(sentences):
        for sent in sorted_sentences:
            if sent[0] not in summary_sentences:
                summary_sentences.append(sent[0])
                break
    
    return " ".join(summary_sentences[:num_sentences])

def main():
    # Header
    st.markdown('<h1 class="main-header">🧠 Named Entity Recognition Explorer</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("🎛️ Controls")
    
    # Load models
    with st.spinner("Loading models..."):
        model = load_ner_model()
        spacy_nlp = load_spacy_model()
        token2idx, idx2tag, maxlen = load_mappings()
    
    if model is None:
        st.error("❌ Could not load the NER model. Please ensure 'bilstm_lstm_model.h5' is in the current directory.")
        return
    
    # Input section - Choose input type
    input_type = st.sidebar.radio("Choose input type:", ["📝 Text Input", "📄 PDF Upload"])
    
    text_input = ""
    pdf_text = ""
    
    if input_type == "📝 Text Input":
        st.sidebar.subheader("📝 Input Text")
        
        # Sample texts
        sample_texts = {
            "Medical Text": "Dr. Sarah Anderson, a renowned cardiologist at Mount Sinai Hospital in New York, recently published a study in the Journal of Cardiology on October 5, 2023.",
            "Tech News": "Apple Inc. is planning to open a new store in San Francisco next year. Tim Cook, the CEO of Apple, announced the news during a press conference in New York City.",
            "Historical": "On Monday, October 20, 2025, John Doe, a software engineer at Google, flew from New York to London for a conference organized by Tech Solutions Inc.",
            "Custom": ""
        }
        
        selected_sample = st.sidebar.selectbox("Choose a sample text:", list(sample_texts.keys()))
        
        if selected_sample == "Custom":
            text_input = st.sidebar.text_area("Enter your text:", height=100)
        else:
            text_input = st.sidebar.text_area("Enter your text:", value=sample_texts[selected_sample], height=100)
    
    else:  # PDF Upload
        st.sidebar.subheader("📄 Upload PDF")
        uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type="pdf")
        
        if uploaded_file is not None:
            with st.spinner("Extracting text from PDF..."):
                pdf_text = extract_text_from_pdf(uploaded_file)
            
            if pdf_text.strip():
                st.sidebar.success(f"✅ PDF loaded successfully!")
                st.sidebar.info(f"📊 Extracted {len(pdf_text.split())} words, {len(pdf_text.split('.'))} sentences")
                text_input = pdf_text  # Use PDF text as input
            else:
                st.sidebar.error("❌ Could not extract text from PDF. Please try another file.")
    
    # Analysis options
    st.sidebar.subheader("🔧 Analysis Options")
    show_comparison = st.sidebar.checkbox("Compare with spaCy", value=True)
    show_visualization = st.sidebar.checkbox("Show entity distribution", value=True)
    
    # PDF-specific options
    summarize_pdf = False
    summary_sentences = 5
    if input_type == "📄 PDF Upload":
        st.sidebar.subheader("📋 PDF Options")
        summarize_pdf = st.sidebar.checkbox("Generate Summary", value=True)
        summary_sentences = st.sidebar.slider("Summary Length (sentences)", min_value=2, max_value=10, value=5)
    
    # Main content
    analyze_button = st.sidebar.button("🚀 Analyze Text", type="primary")
    
    # Trigger analysis on button click or when PDF is uploaded
    should_analyze = analyze_button or (text_input and input_type == "📝 Text Input") or (input_type == "📄 PDF Upload" and pdf_text)
    
    if should_analyze:
        if not text_input.strip():
            st.warning("Please enter some text or upload a PDF to analyze.")
            return
        
        # For PDF upload, show additional features
        if input_type == "📄 PDF Upload" and pdf_text:
            st.subheader("📄 PDF Analysis")
            
            # Show extracted text preview
            with st.expander("📖 View Extracted PDF Text", expanded=False):
                st.text_area("PDF Content:", pdf_text[:2000], height=200, disabled=True)
                if len(pdf_text) > 2000:
                    st.info(f"Showing first 2000 characters of {len(pdf_text)} total characters")
            
            # Text Summarization for PDF
            if summarize_pdf and spacy_nlp:
                st.subheader("📝 Text Summary")
                with st.spinner("Generating summary..."):
                    summary = summarize_text(pdf_text, spacy_nlp, num_sentences=summary_sentences)
                if summary:
                    st.info(summary)
                    st.download_button(
                        label="📥 Download Summary",
                        data=summary,
                        file_name="pdf_summary.txt",
                        mime="text/plain"
                    )
            
            st.markdown("---")
            
            # Perform NER using spaCy for PDF
            if spacy_nlp:
                st.subheader("🔍 Named Entity Recognition")
                with st.spinner("Performing NER on PDF text..."):
                    spacy_entities = perform_spacy_ner(pdf_text, spacy_nlp)
                
                if spacy_entities:
                    st.markdown("**Identified Entities:**")
                    
                    # Create better visualization using entities
                    doc = spacy_nlp(pdf_text)
                    entities_html = "<div style='line-height: 2; font-size: 1.1rem;'>"
                    
                    # Map spaCy labels to our tag format
                    label_mapping = {
                        'PERSON': 'B-per', 'ORG': 'B-org', 'GPE': 'B-gpe',
                        'LOC': 'B-geo', 'DATE': 'B-tim', 'TIME': 'B-tim',
                        'MONEY': 'B-art', 'EVENT': 'B-eve', 'NORP': 'B-nat',
                        'CARDINAL': 'B-art', 'ORDINAL': 'B-art', 'PERCENT': 'B-art',
                        'QUANTITY': 'B-art', 'PRODUCT': 'B-art', 'LANGUAGE': 'B-nat'
                    }
                    
                    # Create a mapping of character positions to entities
                    char_to_entity = {}
                    for ent in doc.ents:
                        tag_class = label_mapping.get(ent.label_, 'B-geo')
                        for i in range(ent.start_char, ent.end_char):
                            char_to_entity[i] = (tag_class, ent.label_)
                    
                    # Build HTML with entity highlighting
                    current_pos = 0
                    for ent in sorted(doc.ents, key=lambda x: x.start_char):
                        # Add text before entity
                        if ent.start_char > current_pos:
                            entities_html += f"<span>{pdf_text[current_pos:ent.start_char]}</span>"
                        # Add entity
                        tag_class = label_mapping.get(ent.label_, 'B-geo')
                        entity_text = pdf_text[ent.start_char:ent.end_char]
                        entities_html += f"<span class='entity-tag {tag_class}'>{entity_text}</span>"
                        current_pos = ent.end_char
                    
                    # Add remaining text
                    if current_pos < len(pdf_text):
                        entities_html += f"<span>{pdf_text[current_pos:]}</span>"
                    
                    entities_html += "</div>"
                    st.markdown(entities_html, unsafe_allow_html=True)
                    
                    # Entity details table
                    entity_df = pd.DataFrame(spacy_entities, columns=['Entity', 'Label'])
                    st.subheader("📋 Entity Details")
                    st.dataframe(entity_df, use_container_width=True)
                    
                    # Entity statistics
                    col_pdf1, col_pdf2 = st.columns(2)
                    with col_pdf1:
                        st.metric("Total Entities", len(spacy_entities))
                        st.metric("Unique Entity Types", len(set([label for _, label in spacy_entities])))
                    with col_pdf2:
                        entity_counts = Counter([label for _, label in spacy_entities])
                        st.metric("Most Common", entity_counts.most_common(1)[0][0] if entity_counts else "N/A")
                    
                    # Entity distribution chart
                    if show_visualization and spacy_entities:
                        st.subheader("📊 Entity Distribution")
                        fig = px.pie(
                            values=list(entity_counts.values()),
                            names=list(entity_counts.keys()),
                            title="Entity Type Distribution",
                            color_discrete_sequence=px.colors.qualitative.Set3
                        )
                        fig.update_traces(textposition='inside', textinfo='percent+label')
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No entities detected in the PDF text.")
            
            st.markdown("---")
        
        # Regular NER analysis (for text input or as comparison)
        # Create columns for layout
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📊 NER Analysis Results")
            
            # Predict entities using our model
            with st.spinner("Analyzing text with BiLSTM-LSTM model..."):
                ner_results = predict_ner(text_input, model, token2idx, idx2tag, maxlen)
            
            if ner_results:
                # Display results
                st.markdown("**Identified Entities:**")
                st.markdown(create_entity_visualization(ner_results), unsafe_allow_html=True)
                
                # Entity details
                entities = [(word, tag) for word, tag in ner_results if tag != 'O']
                if entities:
                    st.subheader("📋 Entity Details")
                    entity_df = pd.DataFrame(entities, columns=['Word', 'Tag'])
                    st.dataframe(entity_df, use_container_width=True)
                else:
                    st.info("No entities detected in the text.")
            else:
                st.error("Failed to analyze the text.")
        
        with col2:
            st.subheader("📈 Statistics")
            
            if ner_results:
                entities = [(word, tag) for word, tag in ner_results if tag != 'O']
                
                # Metrics
                col2_1, col2_2 = st.columns(2)
                with col2_1:
                    st.metric("Total Entities", len(entities))
                    st.metric("Unique Types", len(set([tag for _, tag in entities])))
                with col2_2:
                    st.metric("Total Words", len(text_input.split()))
                    st.metric("Entity Density", f"{len(entities)/len(text_input.split())*100:.1f}%")
                
                # Entity distribution chart
                if show_visualization and entities:
                    st.subheader("📊 Entity Distribution")
                    fig = visualize_entities(ner_results)
                    if fig:
                        st.plotly_chart(fig, use_container_width=True)
        
        # Comparison with spaCy
        if show_comparison and spacy_nlp:
            st.markdown("---")
            st.subheader("🆚 Comparison with spaCy")
            
            comparison_df, spacy_entities = compare_with_spacy(text_input, ner_results, spacy_nlp)
            
            col3, col4 = st.columns(2)
            
            with col3:
                st.markdown("**Our Model Results:**")
                our_entities = [(word, tag) for word, tag in ner_results if tag != 'O']
                if our_entities:
                    our_df = pd.DataFrame(our_entities, columns=['Word', 'Tag'])
                    st.dataframe(our_df, use_container_width=True)
                else:
                    st.info("No entities detected by our model.")
            
            with col4:
                st.markdown("**spaCy Results:**")
                if spacy_entities:
                    spacy_df = pd.DataFrame(spacy_entities, columns=['Word', 'Label'])
                    st.dataframe(spacy_df, use_container_width=True)
                else:
                    st.info("No entities detected by spaCy.")
            
            # Comparison metrics
            st.subheader("📊 Model Comparison")
            st.dataframe(comparison_df, use_container_width=True)
        
        # Entity type legend
        st.markdown("---")
        st.subheader("🏷️ Entity Type Legend")
        
        entity_types = {
            'B-geo/I-geo': 'Geographic locations',
            'B-per/I-per': 'Person names',
            'B-org/I-org': 'Organizations',
            'B-tim/I-tim': 'Time expressions',
            'B-gpe/I-gpe': 'Geopolitical entities',
            'B-art/I-art': 'Artifacts',
            'B-eve/I-eve': 'Events',
            'B-nat/I-nat': 'Nationalities',
            'O': 'Other/Non-entity'
        }
        
        legend_cols = st.columns(3)
        for i, (tag, description) in enumerate(entity_types.items()):
            with legend_cols[i % 3]:
                st.markdown(f"**{tag}**: {description}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666;'>
            <p>🧠 Named Entity Recognition Explorer | Built with Streamlit & TensorFlow</p>
        </div>
        """, 
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()
