import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
import ast
import math

current_directory = Path(__file__).resolve().parent
csv_file_path = current_directory / "preprocessed_data.csv"

# Constants
ACCEPTANCE_WEIGHT = 0.3
ENGAGEMENT_WEIGHT = 0.5
SUBMISSION_WEIGHT = 0.2
SMOOTHING_FACTOR = 100000
K = 5 # For ranking metrics

class TextProcessor:
    def __init__(self, text_data):
        self.text_data = text_data
        self.text_preprocessor = TfidfVectorizer(stop_words='english')

    def preprocess_text_data(self):
        self.text_data.fillna('', inplace=True)
        return self.text_preprocessor.fit_transform(self.text_data)

class PopularityCalculator:
    def __init__(self, acceptance, engagement, submission):
        self.acceptance = acceptance
        self.engagement = engagement
        self.submission = submission

    def calculate_engagement_score(self):
        total_engagement = self.acceptance.fillna(0) + self.engagement.fillna(0) + SMOOTHING_FACTOR
        max_engagement = total_engagement.max()
        return total_engagement / max_engagement

    def normalize_series(self, series):
        return (series - series.min()) / (series.max() - series.min())

    def calculate_popularity_score(self):
        return (
            self.normalize_series(self.acceptance) * ACCEPTANCE_WEIGHT +
            self.normalize_series(self.engagement) * ENGAGEMENT_WEIGHT +
            self.normalize_series(self.submission) * SUBMISSION_WEIGHT
        )

class ProblemRecommender:
    @staticmethod
    def recommend_similar_problems(df, problem_id, X_processed, n=10):
        idx = df[df['id'] == problem_id].index
        if len(idx) == 0:
            return pd.DataFrame()
        idx = idx[0]
        sim_scores = cosine_similarity(X_processed[idx], X_processed).flatten()
        sim_scores[idx] = 0 # Exclude the problem itself
        sim_indices = sim_scores.argsort()[-n:][::-1]
        return df.iloc[sim_indices]

    @staticmethod
    def recommend_top_problems(df, n=10):
        return df.sort_values(by='popularity_score', ascending=False).head(n)

def parse_similar_questions(similar_questions_str):
    """Parse the similar_questions string into a list of titles."""
    try:
        if pd.isna(similar_questions_str):
            return []
        similar_questions = ast.literal_eval(similar_questions_str)
        return [title.strip("'").strip() for title in similar_questions if title.strip("'")]
    except (ValueError, SyntaxError):
        return []

def calculate_ranking_metrics(recommended_titles, relevant_titles, k=5):
    """Calculate Precision@K, Recall@K, MAP@K, and NDCG@K."""
    recommended_k = recommended_titles[:k]
    relevant_set = set(relevant_titles)
    # Debugging: Print recommended and relevant titles
    print(f"Recommended: {recommended_k}")
    print(f"Relevant: {relevant_set}")
    relevant_count = len([title for title in recommended_k if title in relevant_set])

    precision = relevant_count / k if k > 0 else 0
    recall = relevant_count / len(relevant_set) if len(relevant_set) > 0 else 0

    ap = 0
    num_relevant = 0
    for i, title in enumerate(recommended_k, 1):
        if title in relevant_set:
            num_relevant += 1
            ap += num_relevant / i
    ap = ap / min(len(relevant_set), k) if len(relevant_set) > 0 else 0

    dcg = 0
    for i, title in enumerate(recommended_k, 1):
        if title in relevant_set:
            dcg += 1 / math.log2(i + 1)
    
    idcg = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant_set), k) + 1))
    ndcg = dcg / idcg if idcg > 0 else 0

    return precision, recall, ap, ndcg

def evaluate_recommender(df, k=5):
    """Evaluate the recommender system across all problems."""
    # Debug ground truth
    print("Ground Truth Statistics:")
    print(f"Total problems: {len(df)}")
    print(f"Problems with non-empty similar_questions: {len(df[df['similar_questions'].notna() & (df['similar_questions'] != '[]')])}")
    print(f"Sample similar_questions: {df['similar_questions'].head().tolist()}")
    
    text_processor = TextProcessor(df['problem_description'])
    X_processed = text_processor.preprocess_text_data()

    popularity_calculator = PopularityCalculator(df['acceptance'], df['likes'], df['submission'])
    df['popularity_score'] = popularity_calculator.calculate_popularity_score()

    metrics = []
    for problem_id in df['id']:
        content_based_recs = ProblemRecommender.recommend_similar_problems(df, problem_id, X_processed, n=10)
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

    return metrics_df, avg_metrics

def recommender_system(problem_id=1):
    df = pd.read_csv(csv_file_path)
    df['topic_tags'] = df['topic_tags'].str.replace("'", "")
    
    text_processor = TextProcessor(df['problem_description'])
    X_processed = text_processor.preprocess_text_data()
    
    popularity_calculator = PopularityCalculator(df['acceptance'], df['likes'], df['submission'])
    df['popularity_score'] = popularity_calculator.calculate_popularity_score()

    content_based_recommendations = ProblemRecommender.recommend_similar_problems(df, problem_id=problem_id, X_processed=X_processed)
    popularity_based_recommendations = ProblemRecommender.recommend_top_problems(content_based_recommendations)

    return popularity_based_recommendations[['title', 'difficulty', 'topic_tags', 'problem_URL']]

if __name__ == "__main__":
    df = pd.read_csv(csv_file_path)
    metrics_df, avg_metrics = evaluate_recommender(df, k=K)

    print("Metrics per Problem:")
    print(metrics_df)
    
    print("\nAverage Metrics:")
    for metric, value in avg_metrics.items():
        print(f"{metric}: {value:.4f}")