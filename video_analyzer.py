#!/usr/bin/env python3
"""
Video Analyzer - Phân tích video và so sánh với đáp án TRAKE
"""

import sys
import os
import json
import csv
from pathlib import Path
from typing import List, Dict, Tuple
import subprocess

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

class VideoAnalyzer:
    """Phân tích video và so sánh với đáp án"""
    
    def __init__(self):
        self.data_dir = Path("data")
        self.submission_dir = Path("submission")
        self.media_info_dir = self.data_dir / "media-info-aic25-b1" / "media-info"
        self.map_dir = self.data_dir / "map-keyframes-aic25-b1"
        
    def get_video_info(self, video_id: str) -> Dict:
        """Lấy thông tin video từ media-info"""
        json_file = self.media_info_dir / f"{video_id}.json"
        if json_file.exists():
            with open(json_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return None
    
    def get_frame_mapping(self, video_id: str) -> List[Dict]:
        """Lấy mapping frame cho video"""
        csv_file = self.map_dir / f"{video_id}.csv"
        if csv_file.exists():
            frames = []
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    frames.append({
                        'n': int(row['n']),
                        'pts_time': float(row['pts_time']),
                        'fps': float(row['fps']),
                        'frame_idx': int(row['frame_idx'])
                    })
            return frames
        return []
    
    def frame_idx_to_time(self, frame_idx: int, frames: List[Dict]) -> float:
        """Chuyển đổi frame_idx thành thời gian (giây)"""
        for frame in frames:
            if frame['frame_idx'] == frame_idx:
                return frame['pts_time']
        return 0.0
    
    def time_to_frame_idx(self, time_seconds: float, frames: List[Dict]) -> int:
        """Chuyển đổi thời gian thành frame_idx"""
        closest_frame = None
        min_diff = float('inf')
        
        for frame in frames:
            diff = abs(frame['pts_time'] - time_seconds)
            if diff < min_diff:
                min_diff = diff
                closest_frame = frame
        
        return closest_frame['frame_idx'] if closest_frame else 0
    
    def analyze_trake_result(self, query_name: str, video_id: str, frame_indices: List[int]):
        """Phân tích kết quả TRAKE cho một video cụ thể"""
        print(f"\n🎬 Analyzing: {video_id}")
        print("=" * 50)
        
        # 1. Lấy thông tin video
        video_info = self.get_video_info(video_id)
        if video_info:
            print(f"📺 Video Title: {video_info['title']}")
            print(f"⏱️  Duration: {video_info['length']} seconds")
            print(f"🔗 URL: {video_info['watch_url']}")
        else:
            print(f"❌ Video info not found for {video_id}")
        
        # 2. Lấy frame mapping
        frames = self.get_frame_mapping(video_id)
        if not frames:
            print(f"❌ Frame mapping not found for {video_id}")
            return
        
        print(f"📊 Total frames: {len(frames)}")
        print(f"🎞️  FPS: {frames[0]['fps'] if frames else 'Unknown'}")
        
        # 3. Phân tích từng frame
        print(f"\n🔍 Frame Analysis:")
        for i, frame_idx in enumerate(frame_indices, 1):
            time_seconds = self.frame_idx_to_time(frame_idx, frames)
            print(f"  E{i} (Frame {frame_idx}): {time_seconds:.2f}s")
            
            # Tìm frame gần nhất
            closest_frame = None
            min_diff = float('inf')
            for frame in frames:
                diff = abs(frame['frame_idx'] - frame_idx)
                if diff < min_diff:
                    min_diff = diff
                    closest_frame = frame
            
            if closest_frame:
                print(f"    Closest frame: {closest_frame['frame_idx']} at {closest_frame['pts_time']:.2f}s")
        
        # 4. Kiểm tra temporal consistency
        print(f"\n⏰ Temporal Analysis:")
        if len(frame_indices) > 1:
            times = [self.frame_idx_to_time(idx, frames) for idx in frame_indices]
            gaps = [times[i+1] - times[i] for i in range(len(times)-1)]
            
            print(f"  Time sequence: {[f'{t:.2f}s' for t in times]}")
            print(f"  Time gaps: {[f'{g:.2f}s' for g in gaps]}")
            
            # Kiểm tra thứ tự thời gian
            if all(gap >= 0 for gap in gaps):
                print(f"  ✅ Chronological order: OK")
            else:
                print(f"  ❌ Non-chronological order detected")
            
            # Kiểm tra khoảng cách hợp lý
            avg_gap = sum(gaps) / len(gaps)
            print(f"  📊 Average gap: {avg_gap:.2f}s")
            
            if 1.0 <= avg_gap <= 30.0:
                print(f"  ✅ Reasonable gaps")
            else:
                print(f"  ⚠️  Unusual gaps detected")
    
    def compare_with_query(self, query_name: str):
        """So sánh kết quả với query"""
        print(f"\n🔍 Comparing with query: {query_name}")
        print("=" * 60)
        
        # 1. Đọc query
        query_file = Path("data/queries-pack-0") / f"{query_name}.txt"
        if not query_file.exists():
            print(f"❌ Query file not found: {query_file}")
            return
        
        with open(query_file, 'r', encoding='utf-8') as f:
            query_content = f.read().strip()
        
        print("📝 Query:")
        print(query_content)
        
        # 2. Đọc submission
        submission_file = self.submission_dir / f"{query_name}.csv"
        if not submission_file.exists():
            print(f"❌ Submission file not found: {submission_file}")
            return
        
        with open(submission_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            results = []
            for row in reader:
                if len(row) >= 4:
                    video_id = row[0]
                    frame_indices = [int(x) for x in row[1:]]
                    results.append({
                        'video_id': video_id,
                        'frame_indices': frame_indices
                    })
        
        print(f"\n📊 Found {len(results)} results")
        
        # 3. Phân tích từng kết quả
        for i, result in enumerate(results[:5], 1):  # Chỉ phân tích 5 kết quả đầu
            print(f"\n{'='*60}")
            self.analyze_trake_result(
                query_name, 
                result['video_id'], 
                result['frame_indices']
            )
    
    def generate_video_playlist(self, query_name: str, output_file: str = "video_playlist.txt"):
        """Tạo playlist để xem video"""
        print(f"\n📋 Generating video playlist for: {query_name}")
        
        # Đọc submission
        submission_file = self.submission_dir / f"{query_name}.csv"
        if not submission_file.exists():
            print(f"❌ Submission file not found: {submission_file}")
            return
        
        with open(submission_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            results = []
            for row in reader:
                if len(row) >= 4:
                    video_id = row[0]
                    frame_indices = [int(x) for x in row[1:]]
                    results.append({
                        'video_id': video_id,
                        'frame_indices': frame_indices
                    })
        
        # Tạo playlist
        playlist_content = []
        playlist_content.append(f"# Video Playlist for {query_name}")
        playlist_content.append(f"# Generated on: {Path().cwd()}")
        playlist_content.append("")
        
        for i, result in enumerate(results, 1):
            video_id = result['video_id']
            frame_indices = result['frame_indices']
            
            # Lấy thông tin video
            video_info = self.get_video_info(video_id)
            frames = self.get_frame_mapping(video_id)
            
            playlist_content.append(f"# Result {i}: {video_id}")
            if video_info:
                playlist_content.append(f"# Title: {video_info['title']}")
                playlist_content.append(f"# URL: {video_info['watch_url']}")
            
            # Tính thời gian cho từng frame
            times = []
            for frame_idx in frame_indices:
                time_seconds = self.frame_idx_to_time(frame_idx, frames) if frames else 0
                times.append(time_seconds)
            
            playlist_content.append(f"# Frames: {frame_indices}")
            playlist_content.append(f"# Times: {[f'{t:.2f}s' for t in times]}")
            
            if video_info:
                # Tạo URL với timestamp
                base_url = video_info['watch_url']
                first_time = times[0] if times else 0
                url_with_time = f"{base_url}&t={int(first_time)}s"
                playlist_content.append(f"{url_with_time}")
            
            playlist_content.append("")
        
        # Lưu playlist
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write('\n'.join(playlist_content))
        
        print(f"✅ Playlist saved to: {output_file}")
        print(f"📋 Total videos: {len(results)}")
    
    def open_video_at_time(self, video_id: str, frame_idx: int):
        """Mở video tại thời điểm cụ thể"""
        video_info = self.get_video_info(video_id)
        if not video_info:
            print(f"❌ Video info not found for {video_id}")
            return
        
        frames = self.get_frame_mapping(video_id)
        if not frames:
            print(f"❌ Frame mapping not found for {video_id}")
            return
        
        time_seconds = self.frame_idx_to_time(frame_idx, frames)
        url = video_info['watch_url']
        url_with_time = f"{url}&t={int(time_seconds)}s"
        
        print(f"🎬 Opening video: {video_id}")
        print(f"📺 Title: {video_info['title']}")
        print(f"⏰ Time: {time_seconds:.2f}s (Frame {frame_idx})")
        print(f"🔗 URL: {url_with_time}")
        
        # Mở URL trong trình duyệt
        try:
            import webbrowser
            webbrowser.open(url_with_time)
            print("✅ Video opened in browser")
        except Exception as e:
            print(f"❌ Failed to open browser: {e}")
            print(f"Please manually open: {url_with_time}")

def main():
    """Main function"""
    analyzer = VideoAnalyzer()
    
    if len(sys.argv) < 2:
        print("🎯 Video Analyzer - TRAKE")
        print("=" * 50)
        print("\nUsage:")
        print("  python video_analyzer.py analyze <query_name>")
        print("  python video_analyzer.py playlist <query_name>")
        print("  python video_analyzer.py open <video_id> <frame_idx>")
        print("\nExamples:")
        print("  python video_analyzer.py analyze query-p1-5-trake")
        print("  python video_analyzer.py playlist query-p1-5-trake")
        print("  python video_analyzer.py open L25_V042 150")
        return
    
    command = sys.argv[1]
    
    if command == "analyze" and len(sys.argv) >= 3:
        query_name = sys.argv[2]
        analyzer.compare_with_query(query_name)
    
    elif command == "playlist" and len(sys.argv) >= 3:
        query_name = sys.argv[2]
        analyzer.generate_video_playlist(query_name)
    
    elif command == "open" and len(sys.argv) >= 4:
        video_id = sys.argv[2]
        frame_idx = int(sys.argv[3])
        analyzer.open_video_at_time(video_id, frame_idx)
    
    else:
        print("❌ Invalid command or missing arguments")
        print("Use: python video_analyzer.py analyze <query_name>")

if __name__ == "__main__":
    main()
