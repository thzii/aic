#!/usr/bin/env python3
"""
TRAKE Accuracy Checker - Kiểm tra tính chính xác thực sự của TRAKE results
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import json
import re

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

class TrakeAccuracyChecker:
    """Kiểm tra tính chính xác của TRAKE results"""
    
    def __init__(self):
        self.data_dir = Path("data")
        self.submission_dir = Path("submission")
        
        # Define semantic patterns for different cooking activities
        self.semantic_patterns = {
            'fish_cooking': {
                'keywords': ['cá', 'fish', 'chiên', 'fry', 'tô', 'bowl', 'đũa', 'chopstick'],
                'actions': ['cho', 'put', 'đổ', 'pour', 'trộn', 'mix', 'kiểm tra', 'check'],
                'objects': ['cá', 'fish', 'bột', 'flour', 'dầu', 'oil', 'tô', 'bowl'],
                'video_patterns': ['L25', 'L24', 'L26']  # Cooking video series
            },
            'bread_baking': {
                'keywords': ['bánh', 'bread', 'bánh mì', 'cắt', 'cut', 'nướng', 'bake', 'chảo', 'pan'],
                'actions': ['cắt', 'cut', 'nướng', 'bake', 'rắc', 'sprinkle', 'lật', 'flip'],
                'objects': ['bánh', 'bread', 'dao', 'knife', 'bột', 'flour', 'thịt', 'meat'],
                'video_patterns': ['L26', 'L25']  # Baking/cooking videos
            },
            'general_cooking': {
                'keywords': ['đầu bếp', 'chef', 'nấu', 'cook', 'chế biến', 'prepare'],
                'actions': ['cho', 'put', 'đổ', 'pour', 'trộn', 'mix', 'nấu', 'cook'],
                'objects': ['thực phẩm', 'food', 'gia vị', 'spice', 'dụng cụ', 'utensil'],
                'video_patterns': ['L25', 'L24', 'L26', 'L27', 'L28']
            }
        }
    
    def analyze_query_semantics(self, query_content: str) -> Dict:
        """Phân tích semantic của query để xác định loại hoạt động"""
        query_lower = query_content.lower()
        
        analysis = {
            'primary_activity': None,
            'confidence': 0.0,
            'detected_patterns': [],
            'semantic_score': 0.0
        }
        
        # Check each pattern
        for activity, pattern in self.semantic_patterns.items():
            score = 0.0
            total_keywords = len(pattern['keywords']) + len(pattern['actions']) + len(pattern['objects'])
            
            # Check keywords
            keyword_matches = sum(1 for keyword in pattern['keywords'] if keyword in query_lower)
            score += keyword_matches / len(pattern['keywords']) * 0.4
            
            # Check actions
            action_matches = sum(1 for action in pattern['actions'] if action in query_lower)
            score += action_matches / len(pattern['actions']) * 0.4
            
            # Check objects
            object_matches = sum(1 for obj in pattern['objects'] if obj in query_lower)
            score += object_matches / len(pattern['objects']) * 0.2
            
            if score > analysis['confidence']:
                analysis['confidence'] = score
                analysis['primary_activity'] = activity
                analysis['detected_patterns'] = pattern
        
        # Calculate semantic score based on complexity and clarity
        events = self.parse_events(query_content)
        analysis['semantic_score'] = self.calculate_semantic_complexity(events)
        
        return analysis
    
    def parse_events(self, query_content: str) -> List[Dict]:
        """Parse events từ query content"""
        events = []
        for line in query_content.splitlines():
            line = line.strip()
            if line.startswith('E'):
                parts = line.split(':', 1)
                if len(parts) == 2:
                    event_num = parts[0].strip()
                    event_desc = parts[1].strip()
                    events.append({
                        'number': event_num,
                        'description': event_desc
                    })
        return events
    
    def calculate_semantic_complexity(self, events: List[Dict]) -> float:
        """Tính toán độ phức tạp semantic của events"""
        if not events:
            return 0.0
        
        total_score = 0.0
        
        for event in events:
            desc = event['description'].lower()
            
            # Length complexity
            length_score = min(len(desc) / 100.0, 1.0)
            
            # Keyword complexity
            keyword_count = len(re.findall(r'\b\w+\b', desc))
            keyword_score = min(keyword_count / 20.0, 1.0)
            
            # Temporal complexity
            temporal_keywords = ['khoảnh khắc', 'đầu tiên', 'cuối cùng', 'tiếp theo', 'sau đó']
            temporal_score = sum(1 for keyword in temporal_keywords if keyword in desc) / len(temporal_keywords)
            
            # Action complexity
            action_keywords = ['lấy', 'cho', 'đổ', 'dùng', 'kiểm tra', 'nhấc', 'cắt', 'nướng', 'rắc', 'lật']
            action_score = sum(1 for keyword in action_keywords if keyword in desc) / len(action_keywords)
            
            event_score = (length_score + keyword_score + temporal_score + action_score) / 4.0
            total_score += event_score
        
        return total_score / len(events)
    
    def evaluate_video_selection(self, query_analysis: Dict, submission_results: List[Dict]) -> Dict:
        """Đánh giá việc chọn video có phù hợp không"""
        evaluation = {
            'video_relevance_score': 0.0,
            'video_diversity_score': 0.0,
            'semantic_alignment_score': 0.0,
            'overall_video_score': 0.0,
            'recommendations': []
        }
        
        if not submission_results:
            return evaluation
        
        # Check video relevance
        relevant_videos = 0
        total_videos = len(submission_results)
        
        for result in submission_results:
            video_id = result['video_id']
            
            # Check if video matches expected pattern
            if query_analysis['detected_patterns']:
                expected_patterns = query_analysis['detected_patterns']['video_patterns']
                if any(pattern in video_id for pattern in expected_patterns):
                    relevant_videos += 1
        
        evaluation['video_relevance_score'] = relevant_videos / total_videos
        
        # Check video diversity
        unique_videos = len(set(r['video_id'] for r in submission_results))
        evaluation['video_diversity_score'] = min(unique_videos / 5.0, 1.0)  # Aim for at least 5 unique videos
        
        # Check semantic alignment
        semantic_alignment = 0.0
        if query_analysis['confidence'] > 0.5:
            semantic_alignment = query_analysis['confidence']
        evaluation['semantic_alignment_score'] = semantic_alignment
        
        # Calculate overall video score
        evaluation['overall_video_score'] = (
            evaluation['video_relevance_score'] * 0.4 +
            evaluation['video_diversity_score'] * 0.3 +
            evaluation['semantic_alignment_score'] * 0.3
        )
        
        # Generate recommendations
        if evaluation['video_relevance_score'] < 0.8:
            evaluation['recommendations'].append("Improve video relevance to query content")
        
        if evaluation['video_diversity_score'] < 0.6:
            evaluation['recommendations'].append("Increase video diversity")
        
        if evaluation['semantic_alignment_score'] < 0.5:
            evaluation['recommendations'].append("Better align video selection with query semantics")
        
        return evaluation
    
    def evaluate_temporal_consistency(self, submission_results: List[Dict]) -> Dict:
        """Đánh giá tính nhất quán về thời gian"""
        evaluation = {
            'chronological_score': 0.0,
            'gap_consistency_score': 0.0,
            'frame_distribution_score': 0.0,
            'overall_temporal_score': 0.0,
            'recommendations': []
        }
        
        if not submission_results:
            return evaluation
        
        chronological_count = 0
        gap_consistency_count = 0
        frame_distribution_count = 0
        
        for result in submission_results:
            frames = result['frame_indices']
            
            # Check chronological order
            if len(frames) > 1:
                if all(frames[i] <= frames[i+1] for i in range(len(frames)-1)):
                    chronological_count += 1
            
            # Check gap consistency
            if len(frames) > 1:
                gaps = [frames[i+1] - frames[i] for i in range(len(frames)-1)]
                if all(10 <= gap <= 200 for gap in gaps):  # Reasonable gaps
                    gap_consistency_count += 1
            
            # Check frame distribution
            if len(frames) > 1:
                frame_span = max(frames) - min(frames)
                if 50 <= frame_span <= 500:  # Reasonable span
                    frame_distribution_count += 1
        
        total_results = len(submission_results)
        evaluation['chronological_score'] = chronological_count / total_results
        evaluation['gap_consistency_score'] = gap_consistency_count / total_results
        evaluation['frame_distribution_score'] = frame_distribution_count / total_results
        
        evaluation['overall_temporal_score'] = (
            evaluation['chronological_score'] * 0.4 +
            evaluation['gap_consistency_score'] * 0.3 +
            evaluation['frame_distribution_score'] * 0.3
        )
        
        # Generate recommendations
        if evaluation['chronological_score'] < 1.0:
            evaluation['recommendations'].append("Ensure all results have chronological frame order")
        
        if evaluation['gap_consistency_score'] < 0.8:
            evaluation['recommendations'].append("Improve frame gap consistency")
        
        if evaluation['frame_distribution_score'] < 0.8:
            evaluation['recommendations'].append("Optimize frame distribution across video timeline")
        
        return evaluation
    
    def evaluate_event_coverage(self, query_events: List[Dict], submission_results: List[Dict]) -> Dict:
        """Đánh giá độ bao phủ của events"""
        evaluation = {
            'event_coverage_score': 0.0,
            'frame_count_consistency': 0.0,
            'event_sequence_score': 0.0,
            'overall_coverage_score': 0.0,
            'recommendations': []
        }
        
        if not query_events or not submission_results:
            return evaluation
        
        expected_event_count = len(query_events)
        
        # Check frame count consistency
        consistent_count = 0
        for result in submission_results:
            if len(result['frame_indices']) == expected_event_count:
                consistent_count += 1
        
        evaluation['frame_count_consistency'] = consistent_count / len(submission_results)
        
        # Check event sequence logic
        sequence_score = 0.0
        for result in submission_results:
            frames = result['frame_indices']
            if len(frames) == expected_event_count:
                # Check if frames represent logical sequence
                if all(frames[i] < frames[i+1] for i in range(len(frames)-1)):
                    sequence_score += 1.0
        
        evaluation['event_sequence_score'] = sequence_score / len(submission_results)
        
        # Overall coverage score
        evaluation['overall_coverage_score'] = (
            evaluation['frame_count_consistency'] * 0.5 +
            evaluation['event_sequence_score'] * 0.5
        )
        
        # Generate recommendations
        if evaluation['frame_count_consistency'] < 1.0:
            evaluation['recommendations'].append(f"Ensure all results have exactly {expected_event_count} frames")
        
        if evaluation['event_sequence_score'] < 0.8:
            evaluation['recommendations'].append("Improve event sequence logic")
        
        return evaluation
    
    def calculate_overall_accuracy(self, query_file: Path, submission_file: Path) -> Dict:
        """Tính toán độ chính xác tổng thể"""
        print(f"🎯 Calculating accuracy for: {query_file.name} -> {submission_file.name}")
        print("=" * 60)
        
        # Read query content
        with open(query_file, 'r', encoding='utf-8') as f:
            query_content = f.read().strip()
        
        # Read submission results
        with open(submission_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        submission_results = []
        for line in lines:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 4:
                    video_id = parts[0].strip()
                    try:
                        frame_indices = [int(part.strip()) for part in parts[1:]]
                        submission_results.append({
                            'video_id': video_id,
                            'frame_indices': frame_indices
                        })
                    except ValueError:
                        continue
        
        # Parse events
        query_events = self.parse_events(query_content)
        
        # Analyze query semantics
        print("📝 Analyzing query semantics...")
        query_analysis = self.analyze_query_semantics(query_content)
        print(f"  Primary activity: {query_analysis['primary_activity']}")
        print(f"  Confidence: {query_analysis['confidence']:.2f}")
        print(f"  Semantic score: {query_analysis['semantic_score']:.2f}")
        
        # Evaluate video selection
        print("\n🎬 Evaluating video selection...")
        video_evaluation = self.evaluate_video_selection(query_analysis, submission_results)
        print(f"  Video relevance: {video_evaluation['video_relevance_score']:.2f}")
        print(f"  Video diversity: {video_evaluation['video_diversity_score']:.2f}")
        print(f"  Semantic alignment: {video_evaluation['semantic_alignment_score']:.2f}")
        print(f"  Overall video score: {video_evaluation['overall_video_score']:.2f}")
        
        # Evaluate temporal consistency
        print("\n⏰ Evaluating temporal consistency...")
        temporal_evaluation = self.evaluate_temporal_consistency(submission_results)
        print(f"  Chronological order: {temporal_evaluation['chronological_score']:.2f}")
        print(f"  Gap consistency: {temporal_evaluation['gap_consistency_score']:.2f}")
        print(f"  Frame distribution: {temporal_evaluation['frame_distribution_score']:.2f}")
        print(f"  Overall temporal score: {temporal_evaluation['overall_temporal_score']:.2f}")
        
        # Evaluate event coverage
        print("\n📋 Evaluating event coverage...")
        coverage_evaluation = self.evaluate_event_coverage(query_events, submission_results)
        print(f"  Frame count consistency: {coverage_evaluation['frame_count_consistency']:.2f}")
        print(f"  Event sequence: {coverage_evaluation['event_sequence_score']:.2f}")
        print(f"  Overall coverage score: {coverage_evaluation['overall_coverage_score']:.2f}")
        
        # Calculate overall accuracy
        overall_accuracy = (
            video_evaluation['overall_video_score'] * 0.4 +
            temporal_evaluation['overall_temporal_score'] * 0.3 +
            coverage_evaluation['overall_coverage_score'] * 0.3
        )
        
        # Compile all recommendations
        all_recommendations = []
        all_recommendations.extend(video_evaluation['recommendations'])
        all_recommendations.extend(temporal_evaluation['recommendations'])
        all_recommendations.extend(coverage_evaluation['recommendations'])
        
        # Remove duplicates
        all_recommendations = list(set(all_recommendations))
        
        # Create final report
        accuracy_report = {
            'query_file': str(query_file),
            'submission_file': str(submission_file),
            'query_analysis': query_analysis,
            'video_evaluation': video_evaluation,
            'temporal_evaluation': temporal_evaluation,
            'coverage_evaluation': coverage_evaluation,
            'overall_accuracy': overall_accuracy,
            'recommendations': all_recommendations,
            'statistics': {
                'total_results': len(submission_results),
                'unique_videos': len(set(r['video_id'] for r in submission_results)),
                'expected_events': len(query_events)
            }
        }
        
        # Print summary
        print(f"\n📊 ACCURACY SUMMARY")
        print("=" * 30)
        print(f"Overall Accuracy: {overall_accuracy:.2f}/1.00")
        print(f"Total Results: {len(submission_results)}")
        print(f"Unique Videos: {len(set(r['video_id'] for r in submission_results))}")
        print(f"Expected Events: {len(query_events)}")
        
        if all_recommendations:
            print(f"\n💡 Recommendations ({len(all_recommendations)}):")
            for i, rec in enumerate(all_recommendations, 1):
                print(f"  {i}. {rec}")
        else:
            print(f"\n✅ No specific recommendations")
        
        return accuracy_report
    
    def check_all_trake_accuracy(self):
        """Kiểm tra độ chính xác của tất cả TRAKE queries"""
        print("🎯 TRAKE Accuracy Checker - AI Challenge 2025")
        print("=" * 60)
        
        # Find all TRAKE query files
        queries_dir = self.data_dir / "queries-pack-0"
        trake_files = list(queries_dir.glob("*trake*.txt"))
        
        if not trake_files:
            print("❌ No TRAKE query files found")
            return
        
        print(f"Found {len(trake_files)} TRAKE query files")
        
        # Find corresponding submission files
        submission_files = list(self.submission_dir.glob("*trake*.csv"))
        
        if not submission_files:
            print("❌ No TRAKE submission files found")
            return
        
        print(f"Found {len(submission_files)} TRAKE submission files")
        
        # Check accuracy for each pair
        all_reports = []
        
        for query_file in trake_files:
            # Find corresponding submission file
            submission_file = None
            for sub_file in submission_files:
                if query_file.stem in sub_file.stem:
                    submission_file = sub_file
                    break
            
            if submission_file is None:
                print(f"⚠️  No submission file found for {query_file.name}")
                continue
            
            # Calculate accuracy
            accuracy_report = self.calculate_overall_accuracy(query_file, submission_file)
            all_reports.append(accuracy_report)
            
            print(f"\n{'='*60}")
        
        # Generate summary
        self.generate_accuracy_summary(all_reports)
        
        return all_reports
    
    def generate_accuracy_summary(self, reports: List[Dict]):
        """Tạo báo cáo tổng hợp về độ chính xác"""
        print("\n" + "=" * 60)
        print("📊 ACCURACY SUMMARY REPORT")
        print("=" * 60)
        
        if not reports:
            print("❌ No reports to summarize")
            return
        
        # Calculate overall statistics
        total_accuracy = sum(report['overall_accuracy'] for report in reports)
        avg_accuracy = total_accuracy / len(reports)
        
        best_accuracy = max(report['overall_accuracy'] for report in reports)
        worst_accuracy = min(report['overall_accuracy'] for report in reports)
        
        print(f"📈 Overall Performance:")
        print(f"  - Total queries: {len(reports)}")
        print(f"  - Average accuracy: {avg_accuracy:.3f}/1.000")
        print(f"  - Best accuracy: {best_accuracy:.3f}/1.000")
        print(f"  - Worst accuracy: {worst_accuracy:.3f}/1.000")
        
        # Component analysis
        avg_video_score = sum(r['video_evaluation']['overall_video_score'] for r in reports) / len(reports)
        avg_temporal_score = sum(r['temporal_evaluation']['overall_temporal_score'] for r in reports) / len(reports)
        avg_coverage_score = sum(r['coverage_evaluation']['overall_coverage_score'] for r in reports) / len(reports)
        
        print(f"\n🔍 Component Analysis:")
        print(f"  - Video Selection: {avg_video_score:.3f}/1.000")
        print(f"  - Temporal Consistency: {avg_temporal_score:.3f}/1.000")
        print(f"  - Event Coverage: {avg_coverage_score:.3f}/1.000")
        
        # Most common recommendations
        all_recommendations = []
        for report in reports:
            all_recommendations.extend(report['recommendations'])
        
        if all_recommendations:
            from collections import Counter
            rec_counts = Counter(all_recommendations)
            print(f"\n💡 Most Common Recommendations:")
            for rec, count in rec_counts.most_common(5):
                print(f"  - {rec}: {count} times")
        
        # Save detailed report
        report_file = Path("trake_accuracy_report.json")
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(reports, f, indent=2, ensure_ascii=False)
        
        print(f"\n📄 Detailed accuracy report saved to: {report_file}")

def main():
    """Main function"""
    checker = TrakeAccuracyChecker()
    
    # Check if specific query is provided
    if len(sys.argv) > 1:
        query_name = sys.argv[1]
        query_file = Path("data/queries-pack-0") / f"{query_name}.txt"
        submission_file = Path("submission") / f"{query_name}.csv"
        
        if query_file.exists() and submission_file.exists():
            checker.calculate_overall_accuracy(query_file, submission_file)
        else:
            print(f"❌ Files not found: {query_file} or {submission_file}")
    else:
        # Check all queries
        checker.check_all_trake_accuracy()

if __name__ == "__main__":
    main()
