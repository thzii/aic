#!/usr/bin/env python3
"""
TRAKE Validation System - Kiểm tra tính chính xác của từng truy vấn
"""

import sys
import os
import csv
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

class TrakeValidator:
    """Validator cho TRAKE queries và results"""
    
    def __init__(self):
        self.data_dir = Path("data")
        self.submission_dir = Path("submission")
        self.indexes_dir = Path("indexes")
        
        # Load metadata để validation
        self.metadata = self.load_metadata()
        
    def load_metadata(self) -> Dict:
        """Load video metadata để validation"""
        try:
            meta_file = self.indexes_dir / "clip_frame_meta.csv"
            if meta_file.exists():
                import pandas as pd
                df = pd.read_csv(meta_file)
                metadata = {}
                for _, row in df.iterrows():
                    video_id = row['video_id']
                    if video_id not in metadata:
                        metadata[video_id] = {
                            'total_frames': 0,
                            'frame_ranges': []
                        }
                    metadata[video_id]['total_frames'] = max(
                        metadata[video_id]['total_frames'], 
                        row['frame_idx']
                    )
                    metadata[video_id]['frame_ranges'].append(row['frame_idx'])
                return metadata
            else:
                print("⚠️  Metadata file not found, using mock data")
                return self.get_mock_metadata()
        except Exception as e:
            print(f"❌ Error loading metadata: {e}")
            return self.get_mock_metadata()
    
    def get_mock_metadata(self) -> Dict:
        """Mock metadata cho testing"""
        return {
            "L25_V042": {"total_frames": 500, "frame_ranges": list(range(1, 501))},
            "L24_V028": {"total_frames": 450, "frame_ranges": list(range(1, 451))},
            "L26_V321": {"total_frames": 600, "frame_ranges": list(range(1, 601))},
            "L25_V041": {"total_frames": 480, "frame_ranges": list(range(1, 481))},
            "L24_V029": {"total_frames": 520, "frame_ranges": list(range(1, 521))},
            "L26_V361": {"total_frames": 550, "frame_ranges": list(range(1, 551))},
            "L26_V362": {"total_frames": 580, "frame_ranges": list(range(1, 581))},
        }
    
    def validate_video_id(self, video_id: str) -> bool:
        """Kiểm tra video_id có hợp lệ không"""
        # Format: L{number}_V{number}
        if not video_id.startswith('L'):
            return False
        if '_V' not in video_id:
            return False
        
        try:
            parts = video_id.split('_V')
            if len(parts) != 2:
                return False
            int(parts[0][1:])  # L{number}
            int(parts[1])      # V{number}
            return True
        except ValueError:
            return False
    
    def validate_frame_indices(self, video_id: str, frame_indices: List[int]) -> Dict:
        """Kiểm tra frame indices có hợp lệ không"""
        result = {
            'valid': True,
            'errors': [],
            'warnings': []
        }
        
        if video_id not in self.metadata:
            result['valid'] = False
            result['errors'].append(f"Video {video_id} not found in metadata")
            return result
        
        max_frame = self.metadata[video_id]['total_frames']
        
        for i, frame_idx in enumerate(frame_indices):
            # Kiểm tra frame index có phải số không
            if not isinstance(frame_idx, int):
                result['valid'] = False
                result['errors'].append(f"Frame {i+1}: {frame_idx} is not a number")
                continue
            
            # Kiểm tra frame index có trong range không
            if frame_idx < 1:
                result['valid'] = False
                result['errors'].append(f"Frame {i+1}: {frame_idx} is less than 1")
            elif frame_idx > max_frame:
                result['valid'] = False
                result['errors'].append(f"Frame {i+1}: {frame_idx} exceeds max frame {max_frame}")
            
            # Kiểm tra frame index có hợp lý không (không quá gần nhau)
            if i > 0:
                prev_frame = frame_indices[i-1]
                gap = abs(frame_idx - prev_frame)
                if gap < 5:
                    result['warnings'].append(f"Frames {i} and {i+1} are very close: {gap} frames")
                elif gap > 200:
                    result['warnings'].append(f"Large gap between frames {i} and {i+1}: {gap} frames")
        
        # Kiểm tra temporal consistency
        if len(frame_indices) > 1:
            if not all(frame_indices[i] <= frame_indices[i+1] for i in range(len(frame_indices)-1)):
                result['warnings'].append("Frame indices are not in chronological order")
        
        return result
    
    def validate_query_content(self, query_file: Path) -> Dict:
        """Kiểm tra nội dung query có hợp lệ không"""
        result = {
            'valid': True,
            'events': [],
            'errors': [],
            'warnings': []
        }
        
        try:
            with open(query_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            if not content:
                result['valid'] = False
                result['errors'].append("Query file is empty")
                return result
            
            # Parse events
            events = []
            for line in content.splitlines():
                line = line.strip()
                if not line:
                    continue
                
                if line.startswith('E'):
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        event_num = parts[0].strip()
                        event_desc = parts[1].strip()
                        events.append({
                            'number': event_num,
                            'description': event_desc
                        })
                    else:
                        result['warnings'].append(f"Invalid event format: {line}")
                else:
                    result['warnings'].append(f"Line without event prefix: {line}")
            
            result['events'] = events
            
            # Kiểm tra số lượng events
            if len(events) < 2:
                result['warnings'].append(f"Only {len(events)} events found, expected at least 2")
            elif len(events) > 5:
                result['warnings'].append(f"Many events found: {len(events)}, may be complex")
            
            # Kiểm tra event numbers
            expected_numbers = [f'E{i+1}' for i in range(len(events))]
            actual_numbers = [event['number'] for event in events]
            if actual_numbers != expected_numbers:
                result['warnings'].append(f"Event numbers mismatch: expected {expected_numbers}, got {actual_numbers}")
            
            # Kiểm tra nội dung events
            for event in events:
                desc = event['description'].lower()
                if len(desc) < 10:
                    result['warnings'].append(f"Event {event['number']} description is very short")
                if len(desc) > 200:
                    result['warnings'].append(f"Event {event['number']} description is very long")
                
                # Kiểm tra từ khóa quan trọng
                important_keywords = ['khoảnh khắc', 'lấy', 'đầu tiên', 'cuối cùng', 'tiếp theo']
                if not any(keyword in desc for keyword in important_keywords):
                    result['warnings'].append(f"Event {event['number']} may lack temporal keywords")
            
        except Exception as e:
            result['valid'] = False
            result['errors'].append(f"Error reading query file: {e}")
        
        return result
    
    def validate_submission_file(self, csv_file: Path) -> Dict:
        """Kiểm tra submission file có hợp lệ không"""
        result = {
            'valid': True,
            'results': [],
            'errors': [],
            'warnings': [],
            'statistics': {
                'total_lines': 0,
                'valid_lines': 0,
                'invalid_lines': 0,
                'unique_videos': set(),
                'frame_ranges': []
            }
        }
        
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
            
            result['statistics']['total_lines'] = len(lines)
            
            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split(',')
                if len(parts) < 4:
                    result['errors'].append(f"Line {line_num}: Invalid format, need at least 4 parts")
                    result['statistics']['invalid_lines'] += 1
                    continue
                
                video_id = parts[0].strip()
                frame_indices = []
                
                try:
                    frame_indices = [int(part.strip()) for part in parts[1:]]
                except ValueError as e:
                    result['errors'].append(f"Line {line_num}: Invalid frame indices: {e}")
                    result['statistics']['invalid_lines'] += 1
                    continue
                
                # Validate video_id
                if not self.validate_video_id(video_id):
                    result['errors'].append(f"Line {line_num}: Invalid video_id format: {video_id}")
                    result['statistics']['invalid_lines'] += 1
                    continue
                
                # Validate frame indices
                frame_validation = self.validate_frame_indices(video_id, frame_indices)
                if not frame_validation['valid']:
                    result['errors'].extend([f"Line {line_num}: {error}" for error in frame_validation['errors']])
                    result['statistics']['invalid_lines'] += 1
                    continue
                
                # Add warnings
                result['warnings'].extend([f"Line {line_num}: {warning}" for warning in frame_validation['warnings']])
                
                # Valid result
                result['results'].append({
                    'video_id': video_id,
                    'frame_indices': frame_indices,
                    'line_number': line_num
                })
                result['statistics']['valid_lines'] += 1
                result['statistics']['unique_videos'].add(video_id)
                result['statistics']['frame_ranges'].append({
                    'min': min(frame_indices),
                    'max': max(frame_indices),
                    'span': max(frame_indices) - min(frame_indices)
                })
            
            # Convert set to list for JSON serialization
            result['statistics']['unique_videos'] = list(result['statistics']['unique_videos'])
            
        except Exception as e:
            result['valid'] = False
            result['errors'].append(f"Error reading submission file: {e}")
        
        return result
    
    def analyze_temporal_consistency(self, results: List[Dict]) -> Dict:
        """Phân tích tính nhất quán về thời gian"""
        analysis = {
            'consistent_videos': [],
            'inconsistent_videos': [],
            'statistics': {
                'total_videos': len(results),
                'consistent_count': 0,
                'inconsistent_count': 0
            }
        }
        
        for result in results:
            video_id = result['video_id']
            frames = result['frame_indices']
            
            # Kiểm tra thứ tự thời gian
            is_chronological = all(frames[i] <= frames[i+1] for i in range(len(frames)-1))
            
            # Kiểm tra khoảng cách hợp lý
            reasonable_gaps = True
            for i in range(len(frames)-1):
                gap = frames[i+1] - frames[i]
                if gap < 0 or gap > 300:  # Gap quá lớn có thể không hợp lý
                    reasonable_gaps = False
                    break
            
            if is_chronological and reasonable_gaps:
                analysis['consistent_videos'].append({
                    'video_id': video_id,
                    'frames': frames,
                    'gaps': [frames[i+1] - frames[i] for i in range(len(frames)-1)]
                })
                analysis['statistics']['consistent_count'] += 1
            else:
                analysis['inconsistent_videos'].append({
                    'video_id': video_id,
                    'frames': frames,
                    'issues': []
                })
                if not is_chronological:
                    analysis['inconsistent_videos'][-1]['issues'].append("Non-chronological order")
                if not reasonable_gaps:
                    analysis['inconsistent_videos'][-1]['issues'].append("Unreasonable gaps")
                analysis['statistics']['inconsistent_count'] += 1
        
        return analysis
    
    def generate_validation_report(self, query_file: Path, submission_file: Path) -> Dict:
        """Tạo báo cáo validation hoàn chỉnh"""
        print(f"\n🔍 Validating: {query_file.name} -> {submission_file.name}")
        print("=" * 60)
        
        report = {
            'query_file': str(query_file),
            'submission_file': str(submission_file),
            'query_validation': None,
            'submission_validation': None,
            'temporal_analysis': None,
            'overall_score': 0,
            'recommendations': []
        }
        
        # Validate query
        print("📝 Validating query content...")
        query_validation = self.validate_query_content(query_file)
        report['query_validation'] = query_validation
        
        if query_validation['valid']:
            print(f"✅ Query is valid with {len(query_validation['events'])} events")
        else:
            print(f"❌ Query has errors: {len(query_validation['errors'])}")
        
        if query_validation['warnings']:
            print(f"⚠️  Query warnings: {len(query_validation['warnings'])}")
        
        # Validate submission
        print("\n📊 Validating submission file...")
        submission_validation = self.validate_submission_file(submission_file)
        report['submission_validation'] = submission_validation
        
        stats = submission_validation['statistics']
        print(f"📈 Statistics:")
        print(f"  - Total lines: {stats['total_lines']}")
        print(f"  - Valid lines: {stats['valid_lines']}")
        print(f"  - Invalid lines: {stats['invalid_lines']}")
        print(f"  - Unique videos: {len(stats['unique_videos'])}")
        
        if submission_validation['errors']:
            print(f"❌ Submission errors: {len(submission_validation['errors'])}")
        if submission_validation['warnings']:
            print(f"⚠️  Submission warnings: {len(submission_validation['warnings'])}")
        
        # Analyze temporal consistency
        print("\n⏰ Analyzing temporal consistency...")
        temporal_analysis = self.analyze_temporal_consistency(submission_validation['results'])
        report['temporal_analysis'] = temporal_analysis
        
        temp_stats = temporal_analysis['statistics']
        print(f"📊 Temporal Analysis:")
        print(f"  - Consistent videos: {temp_stats['consistent_count']}")
        print(f"  - Inconsistent videos: {temp_stats['inconsistent_count']}")
        
        # Calculate overall score
        score = 0
        if query_validation['valid']:
            score += 25
        if submission_validation['valid']:
            score += 25
        if stats['valid_lines'] > 0:
            score += 25
        if temp_stats['consistent_count'] > 0:
            score += 25
        
        report['overall_score'] = score
        
        # Generate recommendations
        recommendations = []
        
        if not query_validation['valid']:
            recommendations.append("Fix query format issues")
        
        if submission_validation['errors']:
            recommendations.append("Fix submission format errors")
        
        if temp_stats['inconsistent_count'] > 0:
            recommendations.append("Improve temporal consistency")
        
        if len(stats['unique_videos']) < 3:
            recommendations.append("Add more video diversity")
        
        if stats['valid_lines'] < 5:
            recommendations.append("Add more valid results")
        
        report['recommendations'] = recommendations
        
        # Print summary
        print(f"\n🎯 Overall Score: {score}/100")
        print(f"📋 Recommendations: {len(recommendations)}")
        for rec in recommendations:
            print(f"  - {rec}")
        
        return report
    
    def validate_all_trake_queries(self):
        """Validate tất cả TRAKE queries"""
        print("🎯 TRAKE Validation System - AI Challenge 2025")
        print("=" * 60)
        
        # Find all TRAKE query files
        queries_dir = Path("data/queries-pack-0")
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
        
        # Validate each pair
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
            
            # Generate validation report
            report = self.generate_validation_report(query_file, submission_file)
            all_reports.append(report)
        
        # Generate summary report
        self.generate_summary_report(all_reports)
        
        return all_reports
    
    def generate_summary_report(self, reports: List[Dict]):
        """Tạo báo cáo tổng hợp"""
        print("\n" + "=" * 60)
        print("📊 SUMMARY REPORT")
        print("=" * 60)
        
        if not reports:
            print("❌ No reports to summarize")
            return
        
        total_score = sum(report['overall_score'] for report in reports)
        avg_score = total_score / len(reports)
        
        print(f"📈 Overall Performance:")
        print(f"  - Total queries: {len(reports)}")
        print(f"  - Average score: {avg_score:.1f}/100")
        print(f"  - Best score: {max(r['overall_score'] for r in reports)}/100")
        print(f"  - Worst score: {min(r['overall_score'] for r in reports)}/100")
        
        # Count issues
        total_errors = sum(len(r['submission_validation']['errors']) for r in reports)
        total_warnings = sum(len(r['submission_validation']['warnings']) for r in reports)
        
        print(f"\n⚠️  Issues Summary:")
        print(f"  - Total errors: {total_errors}")
        print(f"  - Total warnings: {total_warnings}")
        
        # Most common recommendations
        all_recommendations = []
        for report in reports:
            all_recommendations.extend(report['recommendations'])
        
        if all_recommendations:
            from collections import Counter
            rec_counts = Counter(all_recommendations)
            print(f"\n📋 Most Common Recommendations:")
            for rec, count in rec_counts.most_common(5):
                print(f"  - {rec}: {count} times")
        
        # Save detailed report
        report_file = Path("trake_validation_report.json")
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(reports, f, indent=2, ensure_ascii=False)
        
        print(f"\n📄 Detailed report saved to: {report_file}")

def main():
    """Main function"""
    validator = TrakeValidator()
    validator.validate_all_trake_queries()

if __name__ == "__main__":
    main()
