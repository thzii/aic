#!/usr/bin/env python3
"""
Detailed Query Checker - Kiểm tra chi tiết từng truy vấn TRAKE cụ thể
"""

import sys
import os
from pathlib import Path
from typing import List, Dict, Tuple
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

class DetailedQueryChecker:
    """Kiểm tra chi tiết từng truy vấn TRAKE"""
    
    def __init__(self):
        self.data_dir = Path("data")
        self.submission_dir = Path("submission")
        
    def check_specific_query(self, query_name: str):
        """Kiểm tra một truy vấn cụ thể"""
        print(f"🔍 Detailed Check for Query: {query_name}")
        print("=" * 60)
        
        # Find query file
        query_file = self.data_dir / "queries-pack-0" / f"{query_name}.txt"
        if not query_file.exists():
            print(f"❌ Query file not found: {query_file}")
            return
        
        # Find submission file
        submission_file = self.submission_dir / f"{query_name}.csv"
        if not submission_file.exists():
            print(f"❌ Submission file not found: {submission_file}")
            return
        
        # Read and analyze query
        print("📝 QUERY ANALYSIS")
        print("-" * 30)
        self.analyze_query_content(query_file)
        
        # Read and analyze submission
        print("\n📊 SUBMISSION ANALYSIS")
        print("-" * 30)
        self.analyze_submission_content(submission_file)
        
        # Cross-reference analysis
        print("\n🔗 CROSS-REFERENCE ANALYSIS")
        print("-" * 30)
        self.cross_reference_analysis(query_file, submission_file)
        
        # Generate recommendations
        print("\n💡 RECOMMENDATIONS")
        print("-" * 30)
        self.generate_recommendations(query_file, submission_file)
    
    def analyze_query_content(self, query_file: Path):
        """Phân tích chi tiết nội dung query"""
        with open(query_file, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        
        print(f"Query content:")
        print(f"'{content}'")
        print()
        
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
        
        print(f"Parsed {len(events)} events:")
        for event in events:
            print(f"  {event['number']}: {event['description']}")
        
        # Analyze event characteristics
        print(f"\nEvent Analysis:")
        for event in events:
            desc = event['description']
            print(f"\n  {event['number']}:")
            
            # Length analysis
            print(f"    Length: {len(desc)} characters")
            
            # Keyword analysis
            keywords = {
                'temporal': ['khoảnh khắc', 'đầu tiên', 'cuối cùng', 'tiếp theo', 'sau đó'],
                'action': ['lấy', 'cho', 'đổ', 'dùng', 'kiểm tra', 'nhấc'],
                'objects': ['cá', 'tô', 'dĩa', 'bột', 'đũa', 'dầu'],
                'spatial': ['vào', 'ra', 'khỏi', 'chạm', 'trộn']
            }
            
            for category, words in keywords.items():
                found = [word for word in words if word in desc.lower()]
                if found:
                    print(f"    {category.capitalize()} keywords: {', '.join(found)}")
            
            # Complexity analysis
            word_count = len(desc.split())
            print(f"    Word count: {word_count}")
            
            if word_count < 10:
                print(f"    ⚠️  Short description")
            elif word_count > 30:
                print(f"    ⚠️  Long description")
    
    def analyze_submission_content(self, submission_file: Path):
        """Phân tích chi tiết nội dung submission"""
        with open(submission_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        print(f"Submission file: {submission_file}")
        print(f"Total lines: {len(lines)}")
        print()
        
        results = []
        for i, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(',')
            if len(parts) >= 4:
                video_id = parts[0].strip()
                frame_indices = []
                try:
                    frame_indices = [int(part.strip()) for part in parts[1:]]
                except ValueError:
                    print(f"  ❌ Line {i}: Invalid frame indices")
                    continue
                
                results.append({
                    'line': i,
                    'video_id': video_id,
                    'frame_indices': frame_indices
                })
        
        print(f"Valid results: {len(results)}")
        print()
        
        # Analyze each result
        for result in results:
            print(f"Result {result['line']}:")
            print(f"  Video: {result['video_id']}")
            print(f"  Frames: {result['frame_indices']}")
            
            # Frame analysis
            frames = result['frame_indices']
            if len(frames) >= 2:
                gaps = [frames[i+1] - frames[i] for i in range(len(frames)-1)]
                print(f"  Gaps: {gaps}")
                
                # Check temporal consistency
                if all(gap >= 0 for gap in gaps):
                    print(f"  ✅ Chronological order")
                else:
                    print(f"  ❌ Non-chronological order")
                
                # Check reasonable gaps
                if all(0 <= gap <= 300 for gap in gaps):
                    print(f"  ✅ Reasonable gaps")
                else:
                    print(f"  ⚠️  Unusual gaps detected")
            
            print()
        
        # Overall statistics
        if results:
            all_videos = [r['video_id'] for r in results]
            unique_videos = list(set(all_videos))
            
            print(f"Overall Statistics:")
            print(f"  Unique videos: {len(unique_videos)}")
            print(f"  Video diversity: {len(unique_videos)/len(results)*100:.1f}%")
            
            # Video frequency
            from collections import Counter
            video_counts = Counter(all_videos)
            print(f"  Most common video: {video_counts.most_common(1)[0]}")
    
    def cross_reference_analysis(self, query_file: Path, submission_file: Path):
        """Phân tích cross-reference giữa query và submission"""
        # Read query events
        with open(query_file, 'r', encoding='utf-8') as f:
            query_content = f.read().strip()
        
        events = []
        for line in query_content.splitlines():
            line = line.strip()
            if line.startswith('E'):
                parts = line.split(':', 1)
                if len(parts) == 2:
                    events.append(parts[1].strip())
        
        # Read submission results
        with open(submission_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        results = []
        for line in lines:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 4:
                    video_id = parts[0].strip()
                    try:
                        frame_indices = [int(part.strip()) for part in parts[1:]]
                        results.append({
                            'video_id': video_id,
                            'frame_indices': frame_indices
                        })
                    except ValueError:
                        continue
        
        print(f"Cross-reference Analysis:")
        print(f"  Query events: {len(events)}")
        print(f"  Submission results: {len(results)}")
        
        # Check if number of frames matches number of events
        if results:
            avg_frames = sum(len(r['frame_indices']) for r in results) / len(results)
            print(f"  Average frames per result: {avg_frames:.1f}")
            
            if abs(avg_frames - len(events)) <= 1:
                print(f"  ✅ Frame count matches event count")
            else:
                print(f"  ⚠️  Frame count mismatch: expected {len(events)}, got {avg_frames:.1f}")
        
        # Analyze video selection logic
        if results:
            all_videos = [r['video_id'] for r in results]
            video_counts = {}
            for video in all_videos:
                video_counts[video] = video_counts.get(video, 0) + 1
            
            print(f"\nVideo Selection Analysis:")
            print(f"  Total unique videos: {len(video_counts)}")
            
            # Check if videos are related to query content
            query_lower = query_content.lower()
            if 'cá' in query_lower or 'fish' in query_lower:
                cooking_videos = [v for v in video_counts.keys() if any(x in v for x in ['L25', 'L24', 'L26'])]
                print(f"  Cooking-related videos: {len(cooking_videos)}/{len(video_counts)}")
            
            # Check video diversity
            if len(video_counts) >= 3:
                print(f"  ✅ Good video diversity")
            else:
                print(f"  ⚠️  Low video diversity")
    
    def generate_recommendations(self, query_file: Path, submission_file: Path):
        """Tạo recommendations cụ thể"""
        recommendations = []
        
        # Read query
        with open(query_file, 'r', encoding='utf-8') as f:
            query_content = f.read().strip()
        
        events = []
        for line in query_content.splitlines():
            line = line.strip()
            if line.startswith('E'):
                parts = line.split(':', 1)
                if len(parts) == 2:
                    events.append(parts[1].strip())
        
        # Read submission
        with open(submission_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        results = []
        for line in lines:
            line = line.strip()
            if line:
                parts = line.split(',')
                if len(parts) >= 4:
                    video_id = parts[0].strip()
                    try:
                        frame_indices = [int(part.strip()) for part in parts[1:]]
                        results.append({
                            'video_id': video_id,
                            'frame_indices': frame_indices
                        })
                    except ValueError:
                        continue
        
        # Generate specific recommendations
        if len(results) < 5:
            recommendations.append("Add more results (aim for 5-10)")
        
        if results:
            unique_videos = len(set(r['video_id'] for r in results))
            if unique_videos < 3:
                recommendations.append("Increase video diversity")
            
            # Check frame consistency
            for result in results:
                frames = result['frame_indices']
                if len(frames) != len(events):
                    recommendations.append(f"Ensure frame count matches event count ({len(events)} events)")
                    break
                
                # Check temporal order
                if len(frames) > 1:
                    if not all(frames[i] <= frames[i+1] for i in range(len(frames)-1)):
                        recommendations.append("Ensure chronological frame order")
                        break
        
        # Query-specific recommendations
        query_lower = query_content.lower()
        if 'cá' in query_lower:
            recommendations.append("Focus on cooking videos with fish content")
        if 'bột' in query_lower:
            recommendations.append("Look for videos with flour/batter mixing")
        if 'dầu' in query_lower:
            recommendations.append("Search for oil-related cooking scenes")
        
        # Print recommendations
        if recommendations:
            print("Specific Recommendations:")
            for i, rec in enumerate(recommendations, 1):
                print(f"  {i}. {rec}")
        else:
            print("✅ No specific issues detected")
    
    def check_all_trake_queries(self):
        """Kiểm tra tất cả TRAKE queries"""
        print("🎯 Detailed TRAKE Query Checker")
        print("=" * 60)
        
        # Find all TRAKE query files
        queries_dir = self.data_dir / "queries-pack-0"
        trake_files = list(queries_dir.glob("*trake*.txt"))
        
        if not trake_files:
            print("❌ No TRAKE query files found")
            return
        
        print(f"Found {len(trake_files)} TRAKE query files:")
        for f in trake_files:
            print(f"  - {f.stem}")
        
        # Check each query
        for query_file in trake_files:
            query_name = query_file.stem
            print(f"\n{'='*60}")
            self.check_specific_query(query_name)
            print(f"{'='*60}")
            
            # Ask user if they want to continue
            if query_file != trake_files[-1]:
                response = input("\nPress Enter to continue to next query, or 'q' to quit: ")
                if response.lower() == 'q':
                    break

def main():
    """Main function"""
    checker = DetailedQueryChecker()
    
    # Check if specific query is provided
    if len(sys.argv) > 1:
        query_name = sys.argv[1]
        checker.check_specific_query(query_name)
    else:
        # Check all queries
        checker.check_all_trake_queries()

if __name__ == "__main__":
    main()
