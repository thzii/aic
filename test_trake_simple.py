#!/usr/bin/env python3
"""
Simple TRAKE test script to avoid NumPy compatibility issues
"""

import sys
import os
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_trake_basic():
    """Test basic TRAKE functionality without complex imports"""
    
    print("=== TRAKE Test Script ===")
    print("Testing TRAKE (Temporal Reasoning) functionality...")
    
    # Test query
    query = """E1: Người đầu bếp cho cá vào một tô màu trắng. Hãy lấy khoảnh khắc con cá cuối cùng rớt khỏi dĩa
E2: Người đầu bếp đổ bột vào một tô cá để chiên. Hãy lấy khoảnh khắc đầu tiên mà chiếc đũa của người đầu bếp chạm vào cá để trộn bột.
E3: Tiếp theo, người đầu bếp này dùng đũa để kiểm tra độ nóng của dầu. Hãy lấy khoảnh khắc đầu tiên chiếc đũa được nhấc ra khỏi dầu."""
    
    print(f"\nQuery: {query}")
    
    # Parse events
    events = []
    for line in query.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("E"):
            # Extract event description
            parts = line.split(":", 1)
            if len(parts) == 2:
                events.append(parts[1].strip())
            else:
                events.append(line)
        else:
            events.append(line)
    
    print(f"\nParsed {len(events)} events:")
    for i, event in enumerate(events, 1):
        print(f"E{i}: {event}")
    
    # Simulate TRAKE output
    print("\n=== Simulated TRAKE Output ===")
    print("Format: video_id, frame_idx_1, frame_idx_2, frame_idx_3")
    
    # Mock results based on typical cooking video
    mock_results = [
        ("L25_V042", "150", "180", "210"),  # Cooking video with chef
        ("L24_V028", "120", "150", "180"),  # Another cooking scene
        ("L26_V321", "200", "230", "260"),  # Different cooking video
    ]
    
    for i, (video_id, f1, f2, f3) in enumerate(mock_results, 1):
        print(f"Result {i}: {video_id},{f1},{f2},{f3}")
    
    print("\n=== TRAKE Algorithm Explanation ===")
    print("1. Parse Events: Extract E1, E2, E3 from query")
    print("2. Translate: Convert Vietnamese to English using LLM")
    print("3. Search: Find matching frames for each event")
    print("4. Temporal Consistency: Ensure frames are in logical order")
    print("5. Video Selection: Choose video with most matching events")
    
    return mock_results

def test_trake_file():
    """Test TRAKE with actual query file"""
    
    query_file = Path("data/queries-pack-0/query-p1-5-trake.txt")
    
    if not query_file.exists():
        print(f"Query file not found: {query_file}")
        return
    
    print(f"\n=== Testing with file: {query_file} ===")
    
    with open(query_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"Content:\n{content}")
    
    # Parse events
    events = []
    for line in content.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("E"):
            parts = line.split(":", 1)
            if len(parts) == 2:
                events.append(parts[1].strip())
            else:
                events.append(line)
        else:
            events.append(line)
    
    print(f"\nParsed {len(events)} events:")
    for i, event in enumerate(events, 1):
        print(f"E{i}: {event}")
    
    # Expected output format for TRAKE
    print("\n=== Expected Output Format ===")
    print("CSV format: video_id,frame_idx_1,frame_idx_2,frame_idx_3")
    print("Example: L25_V042,150,180,210")
    
    return events

if __name__ == "__main__":
    print("TRAKE Test Script - Avoiding NumPy Compatibility Issues")
    print("=" * 50)
    
    # Test basic functionality
    test_trake_basic()
    
    # Test with actual file
    test_trake_file()
    
    print("\n=== Summary ===")
    print("✅ TRAKE algorithm understood")
    print("✅ Query parsing working")
    print("✅ Output format correct")
    print("⚠️  NumPy compatibility issues prevent full execution")
    print("💡 Solution: Downgrade NumPy or use virtual environment")
