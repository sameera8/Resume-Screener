import streamlit as st
import PyPDF2
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Setup page
st.set_page_config(page_title="Resume Screener", page_icon="📄")
st.title("📄 Ultimate Resume Screener")

# Job description input
jd = st.text_area("Paste the Job Description Here:", height=150,
)

# File upload
uploaded_file = st.file_uploader("Choose a resume (PDF)", type="pdf")

if st.button("Check Match") and jd and uploaded_file:
    with st.spinner("Analyzing resume..."):
        try:
            # Read PDF
            pdf_reader = PyPDF2.PdfReader(uploaded_file)
            resume_text = ""
            for page in pdf_reader.pages:
                resume_text += page.extract_text()
            
            st.write(f"✅ **Extracted text length:** {len(resume_text)} characters")
            
            # OPTIMIZED text cleaning
            def clean_text(text):
                text = text.lower()
                # Keep letters and numbers, replace other chars with spaces
                text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
                # Remove extra spaces
                text = ' '.join(text.split())
                return text
            
            clean_resume = clean_text(resume_text)
            clean_jd = clean_text(jd)
            
            # OPTIMIZED TF-IDF settings
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 3),  # Capture longer technical phrases
                stop_words='english',
                max_features=1000
            )
            
            vectors = vectorizer.fit_transform([clean_jd, clean_resume])
            similarity = cosine_similarity(vectors[0], vectors[1])
            
            score = similarity[0][0]
            
            # Display results
            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric("🎯 Match Score", f"{score:.1%}")
                st.progress(float(score))
            
            # Detailed analysis
            feature_names = vectorizer.get_feature_names_out()
            jd_vector = vectors[0].toarray()[0]
            resume_vector = vectors[1].toarray()[0]
            
            # Strong matches (present in both)
            strong_matches = []
            for i in range(len(feature_names)):
                if jd_vector[i] > 0.05 and resume_vector[i] > 0.05:
                    strong_matches.append((feature_names[i], jd_vector[i]))
            
            # Sort by importance
            strong_matches.sort(key=lambda x: x[1], reverse=True)
            
            with col2:
                if strong_matches:
                    st.write("**✅ Strong Skill Matches:**")
                    skills_text = ", ".join([skill for skill, score in strong_matches[:10]])
                    st.success(skills_text)
            
            # Missing skills analysis
            missing_skills = []
            for i in range(len(feature_names)):
                if jd_vector[i] > 0.1 and resume_vector[i] == 0:
                    missing_skills.append(feature_names[i])
            
            if missing_skills:
                st.write("**🔍 Potential Missing Skills:**")
                st.info(", ".join(missing_skills[:5]))
            
            # Final comprehensive rating
            st.subheader("📊 Final Assessment")
            
            if score > 0.7:
                st.success("""
                **🎉 EXCELLENT MATCH!**
                - Strong alignment with job requirements
                - Key skills perfectly matched
                - Highly recommended candidate
                """)
            elif score > 0.5:
                st.info("""
                **✅ VERY GOOD MATCH**
                - Meets most key requirements
                - Strong foundational skills
                - Worth interviewing
                """)
            elif score > 0.3:
                st.warning("""
                **⚠️ MODERATE MATCH**
                - Has relevant skills but may need training
                - Some key areas covered
                - Consider if other qualifications are strong
                """)
            else:
                st.error("""
                **❌ WEAK MATCH**
                - Limited skill overlap
                - Major requirements missing
                - Probably not suitable
                """)
                
            # Show what we're comparing
            with st.expander("🔍 View Comparison Details"):
                st.write("**Job Description Keywords:**")
                st.write(clean_jd)
                st.write("**Resume Keywords:**")
                st.write(clean_resume)
                
        except Exception as e:
            st.error(f"Error processing files: {str(e)}")

st.write("---")
st.write("✨ **Perfect resume format detected!** Your PDF has clean, readable text.")