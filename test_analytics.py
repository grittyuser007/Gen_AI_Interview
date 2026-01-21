#!/usr/bin/env python3
"""Test analytics visualization generation"""

from backend.interview_analytics import InterviewAnalytics
import sys

# Create analytics instance
analytics = InterviewAnalytics()

# Add test data
print("📊 Adding test data...")
for i in range(1, 6):
    topic = "Python" if i % 2 == 0 else "System Design"
    difficulty = ["easy", "medium", "hard"][i % 3]
    analytics.add_question(f"Question {i}?", topic, difficulty)
    print(f"  ✓ Added Q{i} ({topic}, {difficulty})")

for i in range(5):
    quality = ["poor", "adequate", "good", "excellent"][i % 4]
    response_time = 20 + i * 5
    analytics.add_answer(f"Answer {i+1}", quality, response_time)
    print(f"  ✓ Added Answer {i+1} ({quality}, {response_time}s)")

# Generate report
print("\n📈 Generating comprehensive report...")
try:
    report = analytics.generate_comprehensive_report()
    
    # Check visualizations
    viz = report.get('visualizations', {})
    print(f"\n📊 Visualization Results:")
    for name, data in viz.items():
        if data:
            size_kb = len(data) / 1024
            print(f"  ✅ {name}: {size_kb:.1f} KB")
        else:
            print(f"  ❌ {name}: FAILED")
    
    # Check metrics
    print(f"\n📋 Metrics:")
    print(f"  ✓ Pacing: {len(report.get('pacing_metrics', {}))} items")
    print(f"  ✓ Quality: {len(report.get('quality_trend', {}))} items")
    print(f"  ✓ Topics: {len(report.get('topic_analysis', {}))} items")
    print(f"  ✓ Difficulty: {len(report.get('difficulty_curve', {}))} items")
    
    # Summary
    all_vizs = all(viz.values())
    if all_vizs:
        print(f"\n✅ SUCCESS: All visualizations generated!")
        sys.exit(0)
    else:
        print(f"\n❌ FAILED: Some visualizations missing")
        sys.exit(1)
        
except Exception as e:
    print(f"\n❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
