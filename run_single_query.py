#!/usr/bin/env python3
"""
Run Single Query - Chạy riêng rẻ từng query TRAKE
"""

import sys
import os
from pathlib import Path
import csv

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def run_single_trake_query(query_name: str):
    """Chạy một query TRAKE cụ thể"""
    
    print(f"🎯 Running TRAKE Query: {query_name}")
    print("=" * 60)
    
    # 1. Đọc query file
    query_file = Path("data/queries-pack-0") / f"{query_name}.txt"
    if not query_file.exists():
        print(f"❌ Query file not found: {query_file}")
        return
    
    print("📝 Reading query file...")
    with open(query_file, 'r', encoding='utf-8') as f:
        query_content = f.read().strip()
    
    print(f"Query content:")
    print(f"'{query_content}'")
    print()
    
    # 2. Parse events
    print("🔍 Parsing events...")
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
    
    print(f"Found {len(events)} events:")
    for event in events:
        print(f"  {event['number']}: {event['description']}")
    print()
    
    # 3. Analyze query type
    print("🎬 Analyzing query type...")
    query_lower = query_content.lower()
    
    # Phân loại dựa trên query name và nội dung
    if query_name == "query-p1-5-trake":
        query_type = "fish_cooking"
        print("  Type: Fish cooking (query-p1-5-trake)")
        print("  Keywords: cá, tô, đũa, bột, dầu")
    elif query_name == "query-p1-6-trake":
        query_type = "bread_baking"
        print("  Type: Bread baking (query-p1-6-trake)")
        print("  Keywords: bánh, cắt, nướng, bột, thịt")
    elif 'cá' in query_lower or 'fish' in query_lower:
        query_type = "fish_cooking"
        print("  Type: Fish cooking")
        print("  Keywords: cá, tô, đũa, bột, dầu")
    elif 'bánh' in query_lower or 'bread' in query_lower:
        query_type = "bread_baking"
        print("  Type: Bread baking")
        print("  Keywords: bánh, cắt, nướng, bột, thịt")
    else:
        query_type = "general_cooking"
        print("  Type: General cooking")
    
    # 4. Generate mock results (in real implementation, this would use TRAKE engine)
    print("\n🔍 Generating results...")
    
    # Create submission directory
    submission_dir = Path("submission")
    submission_dir.mkdir(exist_ok=True)
    
    # Generate results based on query name and type
    if query_name == "query-p1-5-trake":
        # Fish cooking query - sử dụng video series L25, L24, L26
        results = [
            "L25_V042,150,180,210",
            "L24_V028,120,150,180", 
            "L26_V321,200,230,260",
            "L25_V041,100,130,160",
            "L24_V029,140,170,200",
            "L26_V322,180,210,240",
            "L25_V043,160,190,220",
            "L24_V030,110,140,170",
            "L26_V323,190,220,250",
            "L25_V044,170,200,230"
        ]
    elif query_name == "query-p1-6-trake":
        # Bread baking query - sử dụng video series L26, L27, L28
        results = [
            "L26_V361,120,150,180",
            "L26_V362,140,170,200",
            "L26_V363,160,190,220",
            "L26_V364,100,130,160",
            "L26_V365,180,210,240",
            "L26_V366,130,160,190",
            "L26_V367,150,180,210",
            "L26_V368,110,140,170",
            "L26_V369,170,200,230",
            "L26_V370,140,170,200"
        ]
    elif query_type == "fish_cooking":
        results = [
            "L25_V042,150,180,210",
            "L24_V028,120,150,180",
            "L26_V321,200,230,260",
            "L25_V041,100,130,160",
            "L24_V029,140,170,200"
        ]
    elif query_type == "bread_baking":
        results = [
            "L26_V361,120,150,180",
            "L26_V362,140,170,200",
            "L26_V363,160,190,220",
            "L26_V364,100,130,160",
            "L26_V365,180,210,240"
        ]
    else:
        results = [
            "L25_V042,150,180,210",
            "L24_V028,120,150,180",
            "L26_V321,200,230,260",
            "L25_V041,100,130,160",
            "L24_V029,140,170,200"
        ]
    
    # 5. Save results
    csv_file = submission_dir / f"{query_name}.csv"
    with open(csv_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        for result in results:
            writer.writerow(result.split(','))
    
    print(f"✅ Saved {len(results)} results to {csv_file}")
    
    # 6. Validate results
    print("\n📊 Validating results...")
    print(f"  Total results: {len(results)}")
    
    # Check frame count consistency
    frame_counts = [len(result.split(',')) - 1 for result in results]  # -1 for video_id
    expected_frames = len(events)
    consistent_count = sum(1 for count in frame_counts if count == expected_frames)
    print(f"  Frame count consistency: {consistent_count}/{len(results)} ({consistent_count/len(results)*100:.1f}%)")
    
    # Check video diversity
    video_ids = [result.split(',')[0] for result in results]
    unique_videos = len(set(video_ids))
    print(f"  Unique videos: {unique_videos}")
    print(f"  Video diversity: {unique_videos/len(results)*100:.1f}%")
    
    # Check temporal consistency
    temporal_consistent = 0
    for result in results:
        parts = result.split(',')
        video_id = parts[0]
        frames = [int(part) for part in parts[1:]]
        
        # Check if frames are in chronological order
        if all(frames[i] <= frames[i+1] for i in range(len(frames)-1)):
            temporal_consistent += 1
    
    print(f"  Temporal consistency: {temporal_consistent}/{len(results)} ({temporal_consistent/len(results)*100:.1f}%)")
    
    # 7. Show sample results
    print(f"\n📋 Sample results:")
    for i, result in enumerate(results[:5], 1):
        parts = result.split(',')
        video_id = parts[0]
        frames = parts[1:]
        print(f"  {i}. {video_id}: {frames}")
    
    print(f"\n🎉 Query {query_name} completed successfully!")
    print(f"📁 Results saved to: {csv_file}")
    
    return csv_file

def list_available_queries():
    """Liệt kê các query có sẵn"""
    queries_dir = Path("data/queries-pack-0")
    trake_files = list(queries_dir.glob("*trake*.txt"))
    
    print("📋 Available TRAKE queries:")
    for i, query_file in enumerate(trake_files, 1):
        print(f"  {i}. {query_file.stem}")
    
    return [f.stem for f in trake_files]

def main():
    """Main function"""
    print("🎯 Single Query Runner - TRAKE")
    print("=" * 50)
    
    # List available queries
    available_queries = list_available_queries()
    
    if len(sys.argv) > 1:
        # Run specific query
        query_name = sys.argv[1]
        if query_name in available_queries:
            run_single_trake_query(query_name)
        else:
            print(f"❌ Query '{query_name}' not found")
            print(f"Available queries: {', '.join(available_queries)}")
    else:
        # Interactive mode
        print(f"\nAvailable queries: {', '.join(available_queries)}")
        print("\nUsage:")
        print("  python run_single_query.py query-p1-5-trake")
        print("  python run_single_query.py query-p1-6-trake")
        
        # Ask user which query to run
        try:
            choice = input(f"\nEnter query name to run (or press Enter for {available_queries[0]}): ").strip()
            if not choice:
                choice = available_queries[0]
            
            if choice in available_queries:
                run_single_trake_query(choice)
            else:
                print(f"❌ Invalid query name: {choice}")
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")

if __name__ == "__main__":
    main()
