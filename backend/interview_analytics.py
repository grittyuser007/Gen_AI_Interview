"""
Interview Analytics and Visualization Module
Provides comprehensive metrics and visualizations for interview analysis
"""

import json
import base64
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import statistics

try:
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend for server environments
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import Rectangle
    import numpy as np
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


class InterviewAnalytics:
    """Calculate and generate analytics from interview session"""
    
    def __init__(self):
        self.questions = []
        self.answers = []
        self.response_times = []  # Time (seconds) from Q asked to answer started
        self.topics = []
        self.answer_qualities = []
        self.question_difficulties = []
        self.timestamps = []
        
    def add_question(self, question: str, topic: str, difficulty: str = "medium", timestamp: float = None):
        """Record a question asked"""
        self.questions.append(question)
        self.topics.append(topic)
        self.question_difficulties.append(difficulty)
        self.timestamps.append(timestamp or datetime.now().timestamp())
    
    def add_answer(self, answer: str, quality: str, response_time: float):
        """Record an answer with response time and quality"""
        self.answers.append(answer)
        self.answer_qualities.append(quality)
        self.response_times.append(response_time)
    
    # ============================================================================
    # PACING METRICS
    # ============================================================================
    
    def get_pacing_metrics(self) -> Dict:
        """Calculate pacing metrics: response times, speed trends"""
        if not self.response_times:
            return {}
        
        metrics = {
            'average_response_time': statistics.mean(self.response_times),
            'median_response_time': statistics.median(self.response_times),
            'min_response_time': min(self.response_times),
            'max_response_time': max(self.response_times),
            'total_time_spent': sum(self.response_times),
            'response_time_std_dev': statistics.stdev(self.response_times) if len(self.response_times) > 1 else 0,
            'response_times': self.response_times
        }
        
        # Detect speed trends (early vs late questions)
        if len(self.response_times) > 2:
            early_avg = statistics.mean(self.response_times[:len(self.response_times)//2])
            late_avg = statistics.mean(self.response_times[len(self.response_times)//2:])
            metrics['speed_trend'] = 'faster' if late_avg < early_avg else 'slower'
            metrics['speed_change_percent'] = ((late_avg - early_avg) / early_avg * 100) if early_avg > 0 else 0
        
        return metrics
    
    def get_time_per_question(self) -> List[Dict]:
        """Get time breakdown per question"""
        result = []
        for i, (q, t) in enumerate(zip(self.questions, self.response_times)):
            result.append({
                'question_num': i + 1,
                'question': q[:100] + '...' if len(q) > 100 else q,
                'time_seconds': round(t, 2),
                'topic': self.topics[i] if i < len(self.topics) else 'general'
            })
        return result
    
    # ============================================================================
    # QUALITY TRENDS
    # ============================================================================
    
    def get_quality_trend(self) -> Dict:
        """Detect answer quality trends (fatigue, improvement, consistency)"""
        if not self.answer_qualities:
            return {}
        
        # Convert quality to numeric (poor=1, adequate=2, good=3, excellent=4)
        quality_map = {'poor': 1, 'adequate': 2, 'good': 3, 'excellent': 4}
        quality_scores = [quality_map.get(q, 2) for q in self.answer_qualities]
        
        metrics = {
            'quality_scores': quality_scores,
            'quality_ratings': self.answer_qualities,
            'average_quality': round(statistics.mean(quality_scores), 2),
            'quality_std_dev': round(statistics.stdev(quality_scores), 2) if len(quality_scores) > 1 else 0
        }
        
        # Detect trend
        if len(quality_scores) > 3:
            first_half = quality_scores[:len(quality_scores)//2]
            second_half = quality_scores[len(quality_scores)//2:]
            first_avg = statistics.mean(first_half)
            second_avg = statistics.mean(second_half)
            
            if second_avg < first_avg - 0.5:
                metrics['trend'] = 'declining'
                metrics['trend_description'] = 'Answer quality declining - possible fatigue'
            elif second_avg > first_avg + 0.5:
                metrics['trend'] = 'improving'
                metrics['trend_description'] = 'Answer quality improving - warming up'
            else:
                metrics['trend'] = 'consistent'
                metrics['trend_description'] = 'Answer quality consistent throughout'
        else:
            metrics['trend'] = 'insufficient_data'
        
        return metrics
    
    # ============================================================================
    # TOPIC HEAT MAP & COVERAGE
    # ============================================================================
    
    def get_topic_analysis(self) -> Dict:
        """Analyze topic coverage and strength"""
        if not self.topics:
            return {}
        
        topic_metrics = {}
        
        for i, topic in enumerate(self.topics):
            if topic not in topic_metrics:
                topic_metrics[topic] = {
                    'count': 0,
                    'qualities': [],
                    'quality_scores': [],
                    'response_times': [],
                    'questions': []
                }
            
            topic_metrics[topic]['count'] += 1
            topic_metrics[topic]['questions'].append(self.questions[i] if i < len(self.questions) else '')
            
            if i < len(self.answer_qualities):
                topic_metrics[topic]['qualities'].append(self.answer_qualities[i])
                quality_map = {'poor': 1, 'adequate': 2, 'good': 3, 'excellent': 4}
                topic_metrics[topic]['quality_scores'].append(quality_map.get(self.answer_qualities[i], 2))
            
            if i < len(self.response_times):
                topic_metrics[topic]['response_times'].append(self.response_times[i])
        
        # Calculate metrics per topic
        result = {}
        for topic, data in topic_metrics.items():
            if data['quality_scores']:
                avg_quality = statistics.mean(data['quality_scores'])
                strength = 'strong' if avg_quality >= 3 else 'weak' if avg_quality < 2 else 'moderate'
            else:
                avg_quality = 0
                strength = 'unknown'
            
            result[topic] = {
                'questions_count': data['count'],
                'average_quality': round(avg_quality, 2),
                'strength': strength,  # 'strong', 'moderate', 'weak'
                'qualities': data['qualities'],
                'average_response_time': round(statistics.mean(data['response_times']), 2) if data['response_times'] else 0,
                'coverage_percent': round(data['count'] / len(self.topics) * 100, 1)
            }
        
        return result
    
    def get_topic_heatmap_data(self) -> Dict:
        """Get data formatted for heatmap visualization"""
        topic_analysis = self.get_topic_analysis()
        
        heatmap_data = {
            'topics': list(topic_analysis.keys()),
            'strengths': [],  # 1-5 scale (1=red, 5=green)
            'coverage': [],    # % of questions on each topic
            'colors': []       # RGB or hex colors
        }
        
        for topic, metrics in topic_analysis.items():
            # 1-5 scale: 1=poor (red), 3=adequate (yellow), 5=excellent (green)
            strength_score = int(metrics['average_quality'] * 1.25)  # Convert 0-4 to 0-5
            heatmap_data['strengths'].append(strength_score)
            heatmap_data['coverage'].append(metrics['coverage_percent'])
            
            # Color mapping
            if strength_score <= 1:
                color = '#FF4444'  # Red
            elif strength_score <= 2:
                color = '#FF9944'  # Orange
            elif strength_score <= 3:
                color = '#FFFF44'  # Yellow
            elif strength_score <= 4:
                color = '#88FF44'  # Light green
            else:
                color = '#44FF44'  # Bright green
            
            heatmap_data['colors'].append(color)
        
        return heatmap_data
    
    # ============================================================================
    # QUESTION DIFFICULTY CURVE
    # ============================================================================
    
    def get_difficulty_curve(self) -> Dict:
        """Analyze how question difficulty progressed and performance on each"""
        if not self.question_difficulties:
            return {}
        
        difficulty_map = {'easy': 1, 'medium': 2, 'hard': 3, 'expert': 4}
        quality_map = {'poor': 1, 'adequate': 2, 'good': 3, 'excellent': 4}
        
        result = {
            'question_sequence': [],
            'difficulties': [],
            'difficulties_numeric': [],
            'quality_on_question': [],
            'response_times_on_question': []
        }
        
        for i, (q, diff) in enumerate(zip(self.questions, self.question_difficulties)):
            result['question_sequence'].append(i + 1)
            result['difficulties'].append(diff)
            result['difficulties_numeric'].append(difficulty_map.get(diff, 2))
            
            if i < len(self.answer_qualities):
                result['quality_on_question'].append(quality_map.get(self.answer_qualities[i], 2))
            
            if i < len(self.response_times):
                result['response_times_on_question'].append(self.response_times[i])
        
        # Analyze performance relative to difficulty
        if result['difficulties_numeric'] and result['quality_on_question']:
            # Correlation: how well they did vs question difficulty
            avg_quality_easy = statistics.mean([
                result['quality_on_question'][i] for i in range(len(result['difficulties_numeric']))
                if result['difficulties_numeric'][i] <= 1
            ]) if any(d <= 1 for d in result['difficulties_numeric']) else 0
            
            avg_quality_hard = statistics.mean([
                result['quality_on_question'][i] for i in range(len(result['difficulties_numeric']))
                if result['difficulties_numeric'][i] >= 3
            ]) if any(d >= 3 for d in result['difficulties_numeric']) else 0
            
            result['quality_consistency'] = 'high' if abs(avg_quality_easy - avg_quality_hard) < 1 else 'varies_by_difficulty'
        
        return result
    
    # ============================================================================
    # DEPTH VS BREADTH
    # ============================================================================
    
    def get_depth_vs_breadth(self) -> Dict:
        """Analyze depth (questions per topic) vs breadth (number of topics)"""
        topic_analysis = self.get_topic_analysis()
        
        return {
            'total_topics': len(topic_analysis),
            'total_questions': len(self.questions),
            'average_depth': round(len(self.questions) / max(len(topic_analysis), 1), 2),
            'max_depth_topic': max(topic_analysis.items(), key=lambda x: x[1]['questions_count']) if topic_analysis else None,
            'breadth_score': len(topic_analysis),  # Number of different topics
            'depth_distribution': {
                t: metrics['questions_count'] for t, metrics in topic_analysis.items()
            }
        }
    
    # ============================================================================
    # VISUALIZATION METHODS
    # ============================================================================
    
    def generate_quality_trend_chart(self) -> Optional[str]:
        """Generate quality trend line chart - returns base64 encoded image"""
        if not MATPLOTLIB_AVAILABLE or not self.answer_qualities:
            return None
        
        try:
            quality_map = {'poor': 1, 'adequate': 2, 'good': 3, 'excellent': 4}
            quality_scores = [quality_map.get(q, 2) for q in self.answer_qualities]
            
            fig, ax = plt.subplots(figsize=(12, 6))
            
            x = list(range(1, len(quality_scores) + 1))
            ax.plot(x, quality_scores, marker='o', linewidth=2, markersize=8, color='#2E86AB')
            ax.fill_between(x, quality_scores, alpha=0.3, color='#2E86AB')
            
            # Add trend line
            if len(quality_scores) > 1:
                z = np.polyfit(x, quality_scores, 1)
                p = np.poly1d(z)
                ax.plot(x, p(x), "--", linewidth=2, color='#A23B72', label='Trend')
            
            ax.set_xlabel('Question Number', fontsize=12, fontweight='bold')
            ax.set_ylabel('Answer Quality', fontsize=12, fontweight='bold')
            ax.set_title('Response Quality Trend', fontsize=14, fontweight='bold')
            ax.set_ylim(0, 4.5)
            ax.set_yticks([1, 2, 3, 4])
            ax.set_yticklabels(['Poor', 'Adequate', 'Good', 'Excellent'])
            ax.grid(True, alpha=0.3)
            ax.legend()
            
            plt.tight_layout()
            
            # Convert to base64
            import io
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode()
            buffer.close()
            plt.close(fig)
            
            return f"data:image/png;base64,{img_base64}"
        except Exception as e:
            print(f"❌ Error generating quality trend chart: {e}")
            import traceback
            traceback.print_exc()
            plt.close('all')
            return None
    
    def generate_topic_heatmap(self) -> Optional[str]:
        """Generate topic heatmap - returns base64 encoded image"""
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        try:
            heatmap_data = self.get_topic_heatmap_data()
            if not heatmap_data['topics']:
                return None
            
            fig, ax = plt.subplots(figsize=(12, 6))
            
            topics = heatmap_data['topics']
            strengths = heatmap_data['strengths']
            coverage = heatmap_data['coverage']
            colors = heatmap_data['colors']
            
            x = list(range(len(topics)))
            bars = ax.bar(x, strengths, color=colors, edgecolor='black', linewidth=2)
            
            # Add coverage labels
            for i, (bar, cov) in enumerate(zip(bars, coverage)):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                       f'{cov:.0f}%\ncoverage',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            ax.set_xlabel('Topics', fontsize=12, fontweight='bold')
            ax.set_ylabel('Strength Score', fontsize=12, fontweight='bold')
            ax.set_title('Topic Heat Map - Strength & Coverage', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels(topics, rotation=45, ha='right')
            ax.set_ylim(0, 5.5)
            ax.set_yticks([1, 2, 3, 4, 5])
            ax.set_yticklabels(['Weak', 'Poor', 'Adequate', 'Good', 'Strong'])
            
            # Add legend
            legend_elements = [
                mpatches.Patch(facecolor='#FF4444', edgecolor='black', label='Weak (1)'),
                mpatches.Patch(facecolor='#FF9944', edgecolor='black', label='Poor (2)'),
                mpatches.Patch(facecolor='#FFFF44', edgecolor='black', label='Adequate (3)'),
                mpatches.Patch(facecolor='#88FF44', edgecolor='black', label='Good (4)'),
                mpatches.Patch(facecolor='#44FF44', edgecolor='black', label='Strong (5)'),
            ]
            ax.legend(handles=legend_elements, loc='upper left', fontsize=10)
            
            plt.tight_layout()
            
            # Convert to base64
            import io
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode()
            buffer.close()
            plt.close(fig)
            
            return f"data:image/png;base64,{img_base64}"
        except Exception as e:
            print(f"❌ Error generating heatmap: {e}")
            import traceback
            traceback.print_exc()
            plt.close('all')
            return None
    
    def generate_difficulty_curve_chart(self) -> Optional[str]:
        """Generate question difficulty curve - returns base64 encoded image"""
        if not MATPLOTLIB_AVAILABLE:
            return None
        
        try:
            diff_data = self.get_difficulty_curve()
            if not diff_data['difficulties_numeric']:
                return None
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
            
            x = diff_data['question_sequence']
            
            # Plot 1: Difficulty progression
            ax1.plot(x, diff_data['difficulties_numeric'], marker='s', linewidth=2, 
                    markersize=8, color='#F18F01', label='Question Difficulty')
            ax1.fill_between(x, diff_data['difficulties_numeric'], alpha=0.3, color='#F18F01')
            ax1.set_ylabel('Difficulty Level', fontsize=11, fontweight='bold')
            ax1.set_title('Question Difficulty Progression', fontsize=13, fontweight='bold')
            ax1.set_ylim(0, 4.5)
            ax1.set_yticks([1, 2, 3, 4])
            ax1.set_yticklabels(['Easy', 'Medium', 'Hard', 'Expert'])
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            # Plot 2: Performance vs Difficulty
            ax2.plot(x, diff_data['quality_on_question'], marker='o', linewidth=2,
                    markersize=8, color='#2E86AB', label='Performance')
            ax2.fill_between(x, diff_data['quality_on_question'], alpha=0.3, color='#2E86AB')
            ax2.set_xlabel('Question Number', fontsize=11, fontweight='bold')
            ax2.set_ylabel('Answer Quality', fontsize=11, fontweight='bold')
            ax2.set_title('Performance on Questions', fontsize=13, fontweight='bold')
            ax2.set_ylim(0, 4.5)
            ax2.set_yticks([1, 2, 3, 4])
            ax2.set_yticklabels(['Poor', 'Adequate', 'Good', 'Excellent'])
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            plt.tight_layout()
            
            # Convert to base64
            import io
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode()
            buffer.close()
            plt.close(fig)
            
            return f"data:image/png;base64,{img_base64}"
        except Exception as e:
            print(f"❌ Error generating difficulty curve: {e}")
            import traceback
            traceback.print_exc()
            plt.close('all')
            return None
    
    def generate_pacing_analysis_chart(self) -> Optional[str]:
        """Generate response time pacing analysis - returns base64 encoded image"""
        if not MATPLOTLIB_AVAILABLE or not self.response_times:
            return None
        
        try:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            x = list(range(1, len(self.response_times) + 1))
            ax.bar(x, self.response_times, color='#06A77D', edgecolor='black', linewidth=1.5)
            
            # Add average line
            avg_time = statistics.mean(self.response_times)
            ax.axhline(y=avg_time, color='red', linestyle='--', linewidth=2, label=f'Avg: {avg_time:.1f}s')
            
            ax.set_xlabel('Question Number', fontsize=12, fontweight='bold')
            ax.set_ylabel('Response Time (seconds)', fontsize=12, fontweight='bold')
            ax.set_title('Pacing Analysis - Time per Question', fontsize=14, fontweight='bold')
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            
            # Convert to base64
            import io
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            img_base64 = base64.b64encode(buffer.read()).decode()
            buffer.close()
            plt.close(fig)
            
            return f"data:image/png;base64,{img_base64}"
        except Exception as e:
            print(f"❌ Error generating pacing chart: {e}")
            import traceback
            traceback.print_exc()
            plt.close('all')
            return None
    
    def generate_all_visualizations(self) -> Dict[str, Optional[str]]:
        """Generate all available visualizations"""
        visualizations = {}
        
        # Generate each visualization
        quality_chart = self.generate_quality_trend_chart()
        if quality_chart:
            visualizations['quality_trend'] = quality_chart
        
        heatmap = self.generate_topic_heatmap()
        if heatmap:
            visualizations['topic_heatmap'] = heatmap
        
        difficulty = self.generate_difficulty_curve_chart()
        if difficulty:
            visualizations['difficulty_curve'] = difficulty
        
        pacing = self.generate_pacing_analysis_chart()
        if pacing:
            visualizations['pacing_analysis'] = pacing
        
        return visualizations
    
    # ============================================================================
    # COMPREHENSIVE METRICS REPORT
    # ============================================================================
    
    def generate_comprehensive_report(self) -> Dict:
        """Generate comprehensive analytics report"""
        return {
            'pacing_metrics': self.get_pacing_metrics(),
            'quality_trend': self.get_quality_trend(),
            'topic_analysis': self.get_topic_analysis(),
            'difficulty_curve': self.get_difficulty_curve(),
            'depth_vs_breadth': self.get_depth_vs_breadth(),
            'time_per_question': self.get_time_per_question(),
            'visualizations': self.generate_all_visualizations()
        }
