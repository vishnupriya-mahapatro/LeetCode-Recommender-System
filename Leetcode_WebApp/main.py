import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import ast
import math
import re

current_directory = Path(__file__).resolve().parent
csv_file_path = current_directory / "preprocessed_data.csv"

# Constants
ACCEPTANCE_WEIGHT = 0.3
ENGAGEMENT_WEIGHT = 0.5
SUBMISSION_WEIGHT = 0.2
SMOOTHING_FACTOR = 100000
K = 10
N_CANDIDATES = 20

def normalize_title(title):
    if pd.isna(title):
        return ""
    title = re.sub(r'^\d+\.\s*', '', title)
    title = re.sub(r'[^\w\s]', '', title).strip().lower()
    return title

def parse_similar_questions(similar_questions_str):
    try:
        if pd.isna(similar_questions_str) or similar_questions_str == '[]':
            return []
        similar_questions = ast.literal_eval(similar_questions_str)
        return [normalize_title(title.strip("'").strip()) for title in similar_questions if title.strip("'")]
    except (ValueError, SyntaxError):
        return []

def calculate_ranking_metrics(recommended_titles, relevant_titles, k=K):
    recommended_titles = [normalize_title(title) for title in recommended_titles[:k]]
    relevant_set = set(relevant_titles)
    
    print(f"Recommended: {recommended_titles}")
    print(f"Relevant: {relevant_set}")
    
    relevant_count = len([title for title in recommended_titles if title in relevant_set])
    precision = relevant_count / k if k > 0 else 0
    recall = relevant_count / len(relevant_set) if len(relevant_set) > 0 else 0
    
    ap = 0
    num_relevant = 0
    for i, title in enumerate(recommended_titles, 1):
        if title in relevant_set:
            num_relevant += 1
            ap += num_relevant / i
    ap = ap / min(len(relevant_set), k) if len(relevant_set) > 0 else 0
    
    dcg = 0
    for i, title in enumerate(recommended_titles, 1):
        if title in relevant_set:
            dcg += 1 / math.log2(i + 1)
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant_set), k) + 1))
    ndcg = dcg / idcg if idcg > 0 else 0
    
    return precision, recall, ap, ndcg

class TextProcessor:
    def __init__(self, text_data, topic_tags):
        self.text_data = text_data
        self.topic_tags = topic_tags
        self.text_preprocessor = TfidfVectorizer(stop_words='english')

    def preprocess_text_data(self):
        self.text_data.fillna('', inplace=True)
        self.topic_tags.fillna('', inplace=True)
        combined_text = self.text_data + ' ' + (self.topic_tags.str.replace("'", "") + ' ') * 3
        return self.text_preprocessor.fit_transform(combined_text)

class PopularityCalculator:
    def __init__(self, acceptance, engagement, submission):
        self.acceptance = acceptance
        self.engagement = engagement
        self.submission = submission

    def normalize_series(self, series):
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return series * 0
        return (series - min_val) / (max_val - min_val)

    def calculate_popularity_score(self):
        return (
            self.normalize_series(self.acceptance) * ACCEPTANCE_WEIGHT +
            self.normalize_series(self.engagement) * ENGAGEMENT_WEIGHT +
            self.normalize_series(self.submission) * SUBMISSION_WEIGHT
        )

def jaccard_similarity(tags1, tags2):
    set1 = set(tags1.split(', '))
    set2 = set(tags2.split(', '))
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union != 0 else 0

class ProblemRecommender:
    @staticmethod
    def recommend_similar_problems(df, problem_id, n=N_CANDIDATES):
        idx = df[df['id'] == problem_id].index
        if len(idx) == 0:
            return pd.DataFrame()
        idx = idx[0]
        target_tags = df.iloc[idx]['topic_tags']
        jaccard_scores = df['topic_tags'].apply(lambda x: jaccard_similarity(target_tags, x))
        jaccard_scores[idx] = 0
        sim_indices = jaccard_scores.argsort()[-n:][::-1]
        return df.iloc[sim_indices]

    @staticmethod
    def recommend_top_problems(df, n=10):
        # Disable popularity sort for evaluation to preserve similarity order
        return df.head(n)

def evaluate_recommender(df, k=K):
    print("Ground Truth Statistics:")
    print(f"Total problems: {len(df)}")
    valid_problems = df[df['similar_questions'].notna() & (df['similar_questions'] != '[]')]
    print(f"Problems with non-empty similar_questions: {len(valid_problems)}")
    print(f"Sample similar_questions: {df['similar_questions'].head().tolist()}")
    
    popularity_calculator = PopularityCalculator(df['acceptance'], df['likes'], df['submission'])
    df['popularity_score'] = popularity_calculator.calculate_popularity_score()
    
    metrics = []
    for problem_id in valid_problems['id']:
        content_based_recs = ProblemRecommender.recommend_similar_problems(df, problem_id)
        recommendations = ProblemRecommender.recommend_top_problems(content_based_recs, n=10)
        recommended_titles = recommendations['title'].tolist()
        
        similar_questions_str = df[df['id'] == problem_id]['similar_questions'].iloc[0]
        relevant_titles = parse_similar_questions(similar_questions_str)
        
        precision, recall, ap, ndcg = calculate_ranking_metrics(recommended_titles, relevant_titles, k)
        metrics.append({
            'problem_id': problem_id,
            'Precision@K': precision,
            'Recall@K': recall,
            'MAP@K': ap,
            'NDCG@K': ndcg
        })
    
    metrics_df = pd.DataFrame(metrics)
    avg_metrics = {
        'Precision@K': metrics_df['Precision@K'].mean(),
        'Recall@K': metrics_df['Recall@K'].mean(),
        'MAP@K': metrics_df['MAP@K'].mean(),
        'NDCG@K': metrics_df['NDCG@K'].mean()
    }
    print("Metrics per Problem:")
    print(metrics_df)
    print("\nAverage Metrics:")
    for metric, value in avg_metrics.items():
        print(f"{metric}: {value:.4f}")

def recommender_system(problem_id=1):
    df = pd.read_csv(csv_file_path)
    df['topic_tags'] = df['topic_tags'].str.replace("'", "")
    
    popularity_calculator = PopularityCalculator(df['acceptance'], df['likes'], df['submission'])
    df['popularity_score'] = popularity_calculator.calculate_popularity_score()
    
    content_based_recommendations = ProblemRecommender.recommend_similar_problems(df, problem_id)
    popularity_based_recommendations = ProblemRecommender.recommend_top_problems(content_based_recommendations)
    
    return popularity_based_recommendations[['title', 'difficulty', 'topic_tags', 'problem_URL']]

if __name__ == "__main__":
    df = pd.read_csv(csv_file_path)
    metrics_df, avg_metrics = evaluate_recommender(df)
    print("Metrics per Problem:")
    print(metrics_df)
    print("\nAverage Metrics:")
    for metric, value in avg_metrics.items():
        print(f"{metric}: {value:.4f}")












"""import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from recommender_system import recommender_system
from analytics import *
from pathlib import Path

current_directory = Path(__file__).resolve().parent
csv_file_path = current_directory / "preprocessed_data.csv"

def main_page():
    st.title('LeetCode: Navigator and Recommender System')
    st.write('Please select an option from the sidebar to get started.')
    
def recommender_system_ui():
    st.title('Hybrid Recommender System')
    problem_id = st.number_input('Enter a Problem ID:', min_value=1, value=1, step=1)
    results_df = recommender_system(problem_id) 

    def get_difficulty_color(difficulty):
        if difficulty == 'Easy':
            return '#4CAF50'  # Green
        elif difficulty == 'Medium':
            return '#FF9800'  # Orange
        else:
            return '#F44336'  # Red

    if not results_df.empty:
        for index, row in results_df.iterrows():
            difficulty_color = get_difficulty_color(row['difficulty'])
            card_html = f'''
            <div style="border-radius: 10px; padding: 20px; box-shadow: 0px 4px 8px rgba(0, 0, 0, 0.1); margin-bottom: 20px;">
                <h2 style="color: {difficulty_color}; font-size: 20px;">{row['title']}</h2>
                <p style="margin-top: -10px; margin-bottom: 10px;">Difficulty: <span style="color: {difficulty_color}; font-weight: bold;">{row['difficulty']}</span></p>
                <p style="margin-top: -10px; margin-bottom: 10px;">Topic Tags: {row['topic_tags']}</p>
                <a href="{row['problem_URL']}" target="_blank" style="text-decoration: none; color: #0078ff; font-size: 14px;">View Problem</a>
            </div>
            '''
            st.markdown(card_html, unsafe_allow_html=True)
    else:
        st.write("No recommendations found.")


def analytics_ui():
    st.title('LeetCode Analytics Dashboard')
    df = pd.read_csv(csv_file_path)

    # Select box options
    options = ['All', 'Premium Status Pie Chart', 'Difficulty Pie Chart',
               'Top Tags Distribution', 'Premium Distribution', 
               'Acceptance Rate Box', 'Topic Tag Comparison']
    
    # User selection
    selected_option = st.selectbox('Select Plot', options)

    if selected_option == 'All':
        st.subheader('LeetCode Problem Premium Status')
        plot_premium_status_pie_chart(df)
        st.subheader('LeetCode Difficulty Level')
        plot_difficulty_pie_chart(df)
        st.subheader('Top 10 Most Common Individual Topic Tags Distribution')
        plot_top_tags_distribution(df)
        st.subheader('Distribution of Difficulty Level in Premium & Not Premium')
        plot_premium_distribution(df)
        st.subheader('Acceptance Rate Across Difficulty Levels')
        plot_acceptance_rate_box(df)
        st.subheader('Comparison of Top Topic Tags Across Difficulty Levels')
        plot_topic_tag_comparison(df)
    elif selected_option == 'Premium Status Pie Chart':
        st.subheader('LeetCode Problem Premium Status')
        plot_premium_status_pie_chart(df)
    elif selected_option == 'Difficulty Pie Chart':
        st.subheader('LeetCode Difficulty Level')
        plot_difficulty_pie_chart(df)
    elif selected_option == 'Top Tags Distribution':
        st.subheader('Top 10 Most Common Individual Topic Tags Distribution')
        plot_top_tags_distribution(df)
    elif selected_option == 'Premium Distribution':
        st.subheader('Distribution of Difficulty Level in Premium & Not Premium')
        plot_premium_distribution(df)
    elif selected_option == 'Acceptance Rate Box':
        st.subheader('Acceptance Rate Across Difficulty Levels')
        plot_acceptance_rate_box(df)
    elif selected_option == 'Topic Tag Comparison':
        st.subheader('Comparison of Top Topic Tags Across Difficulty Levels')
        plot_topic_tag_comparison(df)

# Sidebar navigation
st.sidebar.title('Navigation')
option = st.sidebar.radio('Go to', ('Home', 'Recommender System', 'Analytics'))

if option == 'Home':
    main_page()
elif option == 'Recommender System':
    recommender_system_ui()
elif option == 'Analytics':
    analytics_ui()
"""