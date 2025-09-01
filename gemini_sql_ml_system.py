"""
Advanced SQL Query Generation and Optimization System with Machine Learning
Repository: Gemini_Sql
Author: AI Assistant
Description: A comprehensive ML-powered SQL query generation, optimization, and analytics system
"""

import numpy as np
import pandas as pd
import sqlite3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from transformers import GPT2LMHeadModel, GPT2Tokenizer, AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
import sqlparse
import re
import json
import logging
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import pickle
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

@dataclass
class QueryContext:
    """Data structure to hold query context information"""
    table_schemas: Dict[str, List[str]]
    query_history: List[str]
    user_preferences: Dict[str, Any]
    performance_metrics: Dict[str, float]

class SQLDataset(Dataset):
    """Custom dataset for SQL query training"""
    
    def __init__(self, queries: List[str], tokenizer, max_length: int = 512):
        self.queries = queries
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.queries)
    
    def __getitem__(self, idx):
        query = self.queries[idx]
        encoding = self.tokenizer(
            query,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }

class QueryEmbedding:
    """Generate embeddings for SQL queries using pre-trained models"""
    
    def __init__(self, model_name: str = 'sentence-transformers/all-MiniLM-L6-v2'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single SQL query into embeddings"""
        inputs = self.tokenizer(query, return_tensors='pt', truncation=True, padding=True)
        with torch.no_grad():
            outputs = self.model(**inputs)
            embeddings = outputs.last_hidden_state.mean(dim=1)
        return embeddings.numpy().flatten()
    
    def encode_batch(self, queries: List[str]) -> np.ndarray:
        """Encode multiple queries efficiently"""
        embeddings = []
        for query in queries:
            embeddings.append(self.encode_query(query))
        return np.vstack(embeddings)

class SQLGenerator(nn.Module):
    """Neural network model for SQL query generation"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 256, hidden_dim: int = 512, num_layers: int = 3):
        super(SQLGenerator, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, num_layers, batch_first=True, dropout=0.3)
        self.attention = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim * 2)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(hidden_dim * 2, vocab_size)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        
    def forward(self, x, hidden=None):
        embedded = self.embedding(x)
        lstm_out, hidden = self.lstm(embedded, hidden)
        
        # Apply attention mechanism
        attended, _ = self.attention(lstm_out, lstm_out, lstm_out)
        attended = self.layer_norm(attended + lstm_out)  # Residual connection
        
        # Feed-forward layers
        output = F.relu(self.fc1(attended))
        output = self.dropout(output)
        output = self.fc2(output)
        
        return output, hidden

class QueryOptimizer:
    """ML-based SQL query optimization system"""
    
    def __init__(self):
        self.performance_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.feature_extractor = TfidfVectorizer(max_features=1000, stop_words='english')
        self.is_trained = False
        
    def extract_features(self, query: str) -> Dict[str, float]:
        """Extract features from SQL query for optimization"""
        parsed = sqlparse.parse(query)[0]
        features = {
            'query_length': len(query),
            'num_tokens': len(query.split()),
            'num_joins': query.upper().count('JOIN'),
            'num_subqueries': query.count('(') - query.count(')'),
            'has_order_by': 1 if 'ORDER BY' in query.upper() else 0,
            'has_group_by': 1 if 'GROUP BY' in query.upper() else 0,
            'has_having': 1 if 'HAVING' in query.upper() else 0,
            'num_conditions': query.upper().count('WHERE') + query.upper().count('AND') + query.upper().count('OR'),
            'complexity_score': self._calculate_complexity(query)
        }
        return features
    
    def _calculate_complexity(self, query: str) -> float:
        """Calculate query complexity score"""
        complexity = 0
        complexity += query.upper().count('SELECT') * 1
        complexity += query.upper().count('JOIN') * 3
        complexity += query.upper().count('UNION') * 2
        complexity += query.upper().count('SUBQUERY') * 4
        complexity += len(re.findall(r'\(.*?\)', query)) * 2
        return complexity
    
    def train(self, queries: List[str], execution_times: List[float]):
        """Train the optimization model"""
        features_list = []
        for query in queries:
            features = self.extract_features(query)
            features_list.append(list(features.values()))
        
        X = np.array(features_list)
        X_scaled = self.scaler.fit_transform(X)
        
        self.performance_model.fit(X_scaled, execution_times)
        self.is_trained = True
        logger.info("Query optimization model trained successfully")
    
    def predict_performance(self, query: str) -> float:
        """Predict query execution time"""
        if not self.is_trained:
            logger.warning("Model not trained. Using default prediction.")
            return 1.0
        
        features = self.extract_features(query)
        X = np.array([list(features.values())])
        X_scaled = self.scaler.transform(X)
        
        return self.performance_model.predict(X_scaled)[0]
    
    def suggest_optimizations(self, query: str) -> List[str]:
        """Suggest query optimizations based on analysis"""
        suggestions = []
        query_upper = query.upper()
        
        if 'SELECT *' in query_upper:
            suggestions.append("Replace 'SELECT *' with specific column names to improve performance")
        
        if query_upper.count('JOIN') > 3:
            suggestions.append("Consider breaking down complex joins into smaller queries")
        
        if 'ORDER BY' in query_upper and 'LIMIT' not in query_upper:
            suggestions.append("Add LIMIT clause when using ORDER BY to improve performance")
        
        if query.count('(') != query.count(')'):
            suggestions.append("Check parentheses balance in subqueries")
        
        return suggestions

class QueryClassifier:
    """Classify SQL queries by type and complexity"""
    
    def __init__(self):
        self.classifier = RandomForestClassifier(n_estimators=100, random_state=42)
        self.vectorizer = TfidfVectorizer(max_features=500)
        self.label_encoder = LabelEncoder()
        self.is_trained = False
        
    def preprocess_query(self, query: str) -> str:
        """Preprocess SQL query for classification"""
        # Remove comments
        query = re.sub(r'--.*?\n', '', query)
        query = re.sub(r'/\*.*?\*/', '', query, flags=re.DOTALL)
        
        # Normalize whitespace
        query = re.sub(r'\s+', ' ', query.strip())
        
        return query.upper()
    
    def extract_query_type(self, query: str) -> str:
        """Extract query type (SELECT, INSERT, UPDATE, DELETE, etc.)"""
        query = self.preprocess_query(query)
        
        if query.startswith('SELECT'):
            if 'JOIN' in query:
                return 'SELECT_JOIN'
            elif 'GROUP BY' in query:
                return 'SELECT_GROUP'
            elif 'ORDER BY' in query:
                return 'SELECT_ORDER'
            else:
                return 'SELECT_SIMPLE'
        elif query.startswith('INSERT'):
            return 'INSERT'
        elif query.startswith('UPDATE'):
            return 'UPDATE'
        elif query.startswith('DELETE'):
            return 'DELETE'
        elif query.startswith('CREATE'):
            return 'CREATE'
        elif query.startswith('DROP'):
            return 'DROP'
        else:
            return 'OTHER'
    
    def train(self, queries: List[str]):
        """Train the query classifier"""
        query_types = [self.extract_query_type(q) for q in queries]
        processed_queries = [self.preprocess_query(q) for q in queries]
        
        X = self.vectorizer.fit_transform(processed_queries)
        y = self.label_encoder.fit_transform(query_types)
        
        self.classifier.fit(X, y)
        self.is_trained = True
        logger.info("Query classifier trained successfully")
    
    def classify(self, query: str) -> Tuple[str, float]:
        """Classify a query and return confidence"""
        if not self.is_trained:
            return self.extract_query_type(query), 1.0
        
        processed = self.preprocess_query(query)
        X = self.vectorizer.transform([processed])
        
        prediction = self.classifier.predict(X)[0]
        probabilities = self.classifier.predict_proba(X)[0]
        confidence = max(probabilities)
        
        query_type = self.label_encoder.inverse_transform([prediction])[0]
        return query_type, confidence

class QuerySimilarityEngine:
    """Find similar queries using embeddings and clustering"""
    
    def __init__(self, embedding_model: QueryEmbedding):
        self.embedding_model = embedding_model
        self.query_embeddings = None
        self.queries = []
        self.clusterer = KMeans(n_clusters=10, random_state=42)
        self.clusters_fitted = False
        
    def add_queries(self, queries: List[str]):
        """Add queries to the similarity engine"""
        self.queries.extend(queries)
        new_embeddings = self.embedding_model.encode_batch(queries)
        
        if self.query_embeddings is None:
            self.query_embeddings = new_embeddings
        else:
            self.query_embeddings = np.vstack([self.query_embeddings, new_embeddings])
        
        logger.info(f"Added {len(queries)} queries to similarity engine")
    
    def fit_clusters(self):
        """Fit clustering model on query embeddings"""
        if self.query_embeddings is not None:
            self.clusterer.fit(self.query_embeddings)
            self.clusters_fitted = True
            logger.info("Query clustering model fitted")
    
    def find_similar_queries(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """Find similar queries using cosine similarity"""
        if self.query_embeddings is None:
            return []
        
        query_embedding = self.embedding_model.encode_query(query).reshape(1, -1)
        
        # Calculate cosine similarity
        similarities = np.dot(self.query_embeddings, query_embedding.T).flatten()
        similarities = similarities / (np.linalg.norm(self.query_embeddings, axis=1) * np.linalg.norm(query_embedding))
        
        # Get top-k similar queries
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        similar_queries = []
        for idx in top_indices:
            if idx < len(self.queries):
                similar_queries.append((self.queries[idx], similarities[idx]))
        
        return similar_queries
    
    def get_query_cluster(self, query: str) -> int:
        """Get cluster assignment for a query"""
        if not self.clusters_fitted:
            return -1
        
        query_embedding = self.embedding_model.encode_query(query).reshape(1, -1)
        return self.clusterer.predict(query_embedding)[0]

class DatabaseAnalyzer:
    """Analyze database schema and suggest optimizations"""
    
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.connection = sqlite3.connect(db_path)
        self.schema_info = {}
        self.table_stats = {}
        
    def analyze_schema(self) -> Dict[str, Any]:
        """Analyze database schema"""
        cursor = self.connection.cursor()
        
        # Get all tables
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = cursor.fetchall()
        
        schema_analysis = {}
        
        for table in tables:
            table_name = table[0]
            
            # Get column information
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns = cursor.fetchall()
            
            # Get row count
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            row_count = cursor.fetchone()[0]
            
            schema_analysis[table_name] = {
                'columns': [{'name': col[1], 'type': col[2], 'not_null': col[3], 'primary_key': col[5]} for col in columns],
                'row_count': row_count,
                'column_count': len(columns)
            }
        
        self.schema_info = schema_analysis
        return schema_analysis
    
    def suggest_indexes(self, query_history: List[str]) -> List[str]:
        """Suggest database indexes based on query patterns"""
        suggestions = []
        
        # Analyze WHERE clauses
        where_columns = set()
        join_columns = set()
        
        for query in query_history:
            # Extract columns used in WHERE clauses
            where_matches = re.findall(r'WHERE\s+(\w+)', query.upper())
            where_columns.update(where_matches)
            
            # Extract columns used in JOINs
            join_matches = re.findall(r'JOIN\s+\w+\s+ON\s+\w+\.(\w+)\s*=\s*\w+\.(\w+)', query.upper())
            for match in join_matches:
                join_columns.update(match)
        
        # Suggest indexes for frequently used WHERE columns
        for column in where_columns:
            suggestions.append(f"CREATE INDEX idx_{column} ON table_name ({column})")
        
        # Suggest indexes for JOIN columns
        for column in join_columns:
            suggestions.append(f"CREATE INDEX idx_join_{column} ON table_name ({column})")
        
        return suggestions
    
    def analyze_query_performance(self, query: str) -> Dict[str, Any]:
        """Analyze query performance using EXPLAIN QUERY PLAN"""
        cursor = self.connection.cursor()
        
        try:
            cursor.execute(f"EXPLAIN QUERY PLAN {query}")
            plan = cursor.fetchall()
            
            analysis = {
                'execution_plan': plan,
                'uses_index': any('USING INDEX' in str(step) for step in plan),
                'has_scan': any('SCAN' in str(step) for step in plan),
                'complexity': len(plan)
            }
            
            return analysis
        except Exception as e:
            logger.error(f"Error analyzing query performance: {e}")
            return {'error': str(e)}

class GeminiSQLSystem:
    """Main system integrating all ML components for SQL operations"""
    
    def __init__(self, db_path: Optional[str] = None):
        self.embedding_model = QueryEmbedding()
        self.optimizer = QueryOptimizer()
        self.classifier = QueryClassifier()
        self.similarity_engine = QuerySimilarityEngine(self.embedding_model)
        self.db_analyzer = DatabaseAnalyzer(db_path) if db_path else None
        
        # Initialize query history and context
        self.query_history = []
        self.performance_history = []
        self.context = QueryContext({}, [], {}, {})
        
        logger.info("GeminiSQL System initialized")
    
    def add_query_to_history(self, query: str, execution_time: float = None):
        """Add query to history for learning"""
        self.query_history.append(query)
        if execution_time:
            self.performance_history.append(execution_time)
        
        # Update similarity engine
        self.similarity_engine.add_queries([query])
        
        logger.info(f"Added query to history. Total queries: {len(self.query_history)}")
    
    def train_models(self):
        """Train all ML models with accumulated data"""
        if len(self.query_history) < 10:
            logger.warning("Not enough queries for training. Need at least 10 queries.")
            return
        
        # Train classifier
        self.classifier.train(self.query_history)
        
        # Train optimizer if we have performance data
        if len(self.performance_history) == len(self.query_history):
            self.optimizer.train(self.query_history, self.performance_history)
        
        # Fit similarity clusters
        self.similarity_engine.fit_clusters()
        
        logger.info("All models trained successfully")
    
    def analyze_query(self, query: str) -> Dict[str, Any]:
        """Comprehensive query analysis"""
        analysis = {
            'query': query,
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        # Classify query
        query_type, confidence = self.classifier.classify(query)
        analysis['classification'] = {
            'type': query_type,
            'confidence': confidence
        }
        
        # Predict performance
        predicted_time = self.optimizer.predict_performance(query)
        analysis['performance'] = {
            'predicted_execution_time': predicted_time,
            'optimization_suggestions': self.optimizer.suggest_optimizations(query)
        }
        
        # Find similar queries
        similar_queries = self.similarity_engine.find_similar_queries(query, top_k=3)
        analysis['similar_queries'] = [
            {'query': sq[0], 'similarity': sq[1]} for sq in similar_queries
        ]
        
        # Get cluster assignment
        cluster = self.similarity_engine.get_query_cluster(query)
        analysis['cluster'] = cluster
        
        # Database-specific analysis if available
        if self.db_analyzer:
            db_analysis = self.db_analyzer.analyze_query_performance(query)
            analysis['database_analysis'] = db_analysis
        
        return analysis
    
    def generate_query_suggestions(self, natural_language_input: str) -> List[str]:
        """Generate SQL query suggestions from natural language"""
        # This is a simplified version - in practice, you'd use more sophisticated NLP
        suggestions = []
        
        input_lower = natural_language_input.lower()
        
        if 'select' in input_lower or 'find' in input_lower or 'get' in input_lower:
            if 'all' in input_lower:
                suggestions.append("SELECT * FROM table_name")
            else:
                suggestions.append("SELECT column_name FROM table_name WHERE condition")
        
        if 'count' in input_lower:
            suggestions.append("SELECT COUNT(*) FROM table_name")
        
        if 'average' in input_lower or 'avg' in input_lower:
            suggestions.append("SELECT AVG(column_name) FROM table_name")
        
        if 'join' in input_lower:
            suggestions.append("SELECT * FROM table1 t1 JOIN table2 t2 ON t1.id = t2.id")
        
        if 'group' in input_lower:
            suggestions.append("SELECT column_name, COUNT(*) FROM table_name GROUP BY column_name")
        
        return suggestions
    
    def optimize_query_batch(self, queries: List[str]) -> List[Dict[str, Any]]:
        """Optimize a batch of queries"""
        results = []
        
        for query in queries:
            analysis = self.analyze_query(query)
            results.append(analysis)
        
        return results
    
    def export_model(self, filepath: str):
        """Export trained models"""
        model_data = {
            'optimizer': self.optimizer,
            'classifier': self.classifier,
            'query_history': self.query_history,
            'performance_history': self.performance_history
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Models exported to {filepath}")
    
    def load_model(self, filepath: str):
        """Load pre-trained models"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.optimizer = model_data['optimizer']
        self.classifier = model_data['classifier']
        self.query_history = model_data['query_history']
        self.performance_history = model_data['performance_history']
        
        # Rebuild similarity engine
        if self.query_history:
            self.similarity_engine.add_queries(self.query_history)
            self.similarity_engine.fit_clusters()
        
        logger.info(f"Models loaded from {filepath}")
    
    def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        stats = {
            'total_queries_processed': len(self.query_history),
            'models_trained': {
                'optimizer': self.optimizer.is_trained,
                'classifier': self.classifier.is_trained,
                'similarity_clusters': self.similarity_engine.clusters_fitted
            },
            'query_types_distribution': {},
            'average_query_length': np.mean([len(q) for q in self.query_history]) if self.query_history else 0
        }
        
        # Calculate query type distribution
        if self.query_history:
            types = [self.classifier.extract_query_type(q) for q in self.query_history]
            unique_types, counts = np.unique(types, return_counts=True)
            stats['query_types_distribution'] = dict(zip(unique_types, counts.tolist()))
        
        return stats

# Example usage and testing functions
def create_sample_database():
    """Create a sample database for testing"""
    conn = sqlite3.connect('sample_gemini.db')
    cursor = conn.cursor()
    
    # Create sample tables
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT UNIQUE,
            age INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER,
            product_name TEXT,
            amount REAL,
            order_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    # Insert sample data
    users_data = [
        ('Alice Johnson', 'alice@email.com', 28),
        ('Bob Smith', 'bob@email.com', 35),
        ('Charlie Brown', 'charlie@email.com', 42),
        ('Diana Prince', 'diana@email.com', 30)
    ]
    
    cursor.executemany('INSERT INTO users (name, email, age) VALUES (?, ?, ?)', users_data)
    
    orders_data = [
        (1, 'Laptop', 999.99),
        (2, 'Mouse', 29.99),
        (1, 'Keyboard', 79.99),
        (3, 'Monitor', 299.99),
        (4, 'Headphones', 149.99)
    ]
    
    cursor.executemany('INSERT INTO orders (user_id, product_name, amount) VALUES (?, ?, ?)', orders_data)
    
    conn.commit()
    conn.close()
    
    logger.info("Sample database created successfully")

def demonstrate_system():
    """Demonstrate the GeminiSQL system capabilities"""
    # Create sample database
    create_sample_database()
    
    # Initialize system
    system = GeminiSQLSystem('sample_gemini.db')
    
    # Sample queries for training
    sample_queries = [
        "SELECT * FROM users",
        "SELECT name, email FROM users WHERE age > 30",
        "SELECT COUNT(*) FROM orders",
        "SELECT u.name, o.product_name, o.amount FROM users u JOIN orders o ON u.id = o.user_id",
        "SELECT user_id, SUM(amount) as total_spent FROM orders GROUP BY user_id",
        "SELECT * FROM users ORDER BY age DESC",
        "INSERT INTO users (name, email, age) VALUES ('John Doe', 'john@email.com', 25)",
        "UPDATE users SET age = 29 WHERE name = 'Alice Johnson'",
        "DELETE FROM orders WHERE amount < 50",
        "SELECT AVG(amount) as average_order FROM orders"
    ]
    
    # Add queries to history with simulated execution times
    execution_times = [0.1, 0.2, 0.05, 0.8, 0.4, 0.3, 0.15, 0.12, 0.08, 0.06]
    
    for query, exec_time in zip(sample_queries, execution_times):
        system.add_query_to_history(query, exec_time)
    
    # Train models
    system.train_models()
    
    # Analyze a new query
    test_query = "SELECT u.name, COUNT(o.id) as order_count FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id, u.name"
    analysis = system.analyze_query(test_query)
    
    print("=== Query Analysis Results ===")
    print(json.dumps(analysis, indent=2, default=str))
    
    # Get system statistics
    stats = system.get_system_stats()
    print("\n=== System Statistics ===")
    print(json.dumps(stats, indent=2, default=str))
    
    # Generate suggestions
    suggestions = system.generate_query_suggestions("find all users with their total orders")
    print("\n=== Query Suggestions ===")
    for i, suggestion in enumerate(suggestions, 1):
        print(f"{i}. {suggestion}")
    
    # Database analysis
    if system.db_analyzer:
        schema = system.db_analyzer.analyze_schema()
        print("\n=== Database Schema Analysis ===")
        print(json.dumps(schema, indent=2, default=str))
        
        index_suggestions = system.db_analyzer.suggest_indexes(sample_queries)
        print("\n=== Index Suggestions ===")
        for suggestion in index_suggestions:
            print(f"- {suggestion}")

if __name__ == "__main__":
    demonstrate_system()
