"""
OHAIRE-V3 Behavior Coding Report Generation Module
"""
import json
from datetime import datetime
from typing import Dict, List, Any
from dataclasses import dataclass
import os

@dataclass
class BehaviorCoding:
    category: str
    subcategory: str
    behavior: str
    present: bool
    timestamp: str = ""
    evidence: str = ""

@dataclass
class OHAIREV3Report:
    video_path: str
    video_duration: str
    analysis_time: str
    behavior_coding: Dict[str, Any]
    total_behaviors_present: int
    primary_categories: List[str]
    frame_notes: List[Dict[str, Any]]
    raw_vlm_output: Dict[str, Any]
    token_usage: Dict[str, Any] = None  # Token usage statistics

class ReportGenerator:
    """OHAIRE-V3 Report Generator"""

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_report(self, 
                        video_path: str, 
                        vlm_output: Dict[str, Any], 
                        video_duration: str = "unknown",
                        vlm_inference_instance = None) -> OHAIREV3Report:
        """
        Generate a behavior coding report
        """
        behavior_coding = vlm_output.get("behavior_coding", {})
        total_behaviors = self._count_present_behaviors(behavior_coding)
        primary_categories = self._get_primary_categories(behavior_coding)
        frame_notes = vlm_output.get("frame_by_frame_notes", [])
        token_usage = vlm_output.get("token_usage", {})

        if vlm_inference_instance and hasattr(vlm_inference_instance, 'get_token_stats'):
            cumulative_stats = vlm_inference_instance.get_token_stats()
            token_usage.update({
                "cumulative_stats": cumulative_stats,
                "cost_estimation": self._estimate_cost(cumulative_stats)
            })

        return OHAIREV3Report(
            video_path=video_path,
            video_duration=video_duration,
            analysis_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            behavior_coding=behavior_coding,
            total_behaviors_present=total_behaviors,
            primary_categories=primary_categories,
            frame_notes=frame_notes,
            raw_vlm_output=vlm_output,
            token_usage=token_usage
        )

    def _count_present_behaviors(self, behavior_coding: Dict[str, Any]) -> int:
        """Count total present behaviors"""
        count = 0
        for category_data in behavior_coding.values():
            if isinstance(category_data, dict):
                for subcategory_data in category_data.values():
                    if isinstance(subcategory_data, dict):
                        count += sum(1 for value in subcategory_data.values() if value == 1)
        return count

    def _get_primary_categories(self, behavior_coding: Dict[str, Any]) -> List[str]:
        """Get categories with at least one present behavior"""
        primary_categories = []
        for category_name, category_data in behavior_coding.items():
            if isinstance(category_data, dict):
                for subcategory_data in category_data.values():
                    if isinstance(subcategory_data, dict):
                        if any(value == 1 for value in subcategory_data.values()):
                            primary_categories.append(category_name)
                            break
        return primary_categories

    def _estimate_cost(self, token_stats: Dict[str, int]) -> Dict[str, float]:
        """Estimate API usage cost (USD)"""
        pricing = {
            "input_token_price_per_1k": 0.003,
            "output_token_price_per_1k": 0.009,
            "image_token_price_per_1k": 0.003
        }

        input_cost = (token_stats.get("total_input_tokens", 0) / 1000) * pricing["input_token_price_per_1k"]
        output_cost = (token_stats.get("total_output_tokens", 0) / 1000) * pricing["output_token_price_per_1k"]
        image_cost = (token_stats.get("total_image_tokens", 0) / 1000) * pricing["image_token_price_per_1k"]

        return {
            "input_cost_usd": round(input_cost, 4),
            "output_cost_usd": round(output_cost, 4),
            "image_cost_usd": round(image_cost, 4),
            "total_cost_usd": round(input_cost + output_cost + image_cost, 4),
            "note": "Estimation only. Actual pricing may vary by API provider."
        }

    def save_report_json(self, report: OHAIREV3Report, filename: str = None) -> str:
        """Save report as JSON file"""
        if filename is None:
            video_name = os.path.basename(report.video_path).split('.')[0]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{video_name}_ohaire_v3_{timestamp}.json"

        output_path = os.path.join(self.output_dir, filename)

        report_dict = {
            "video_info": {
                "video_path": report.video_path,
                "video_duration": report.video_duration,
                "analysis_time": report.analysis_time
            },
            "coding_summary": {
                "total_behaviors_present": report.total_behaviors_present,
                "primary_behavior_categories": report.primary_categories,
                "coding_system": "OHAIRE-V3"
            },
            "behavior_coding": report.behavior_coding,
            "frame_by_frame_notes": report.frame_notes,
            "token_usage": report.token_usage,
            "raw_vlm_output": report.raw_vlm_output
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)

        return output_path

    def save_report_markdown(self, report: OHAIREV3Report, filename: str = None) -> str:
        """Save report as Markdown file"""
        if filename is None:
            video_name = os.path.basename(report.video_path).split('.')[0]
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{video_name}_ohaire_v3_{timestamp}.md"

        output_path = os.path.join(self.output_dir, filename)
        markdown_content = self._generate_markdown_content(report)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)

        return output_path

    def _generate_markdown_content(self, report: OHAIREV3Report) -> str:
        """Generate Markdown content for the report"""
        content = f"""# OHAIRE-V3 Human Behavior Coding Report

## Basic Information
- **Video File**: {report.video_path}
- **Video Duration**: {report.video_duration}
- **Analysis Time**: {report.analysis_time}
- **Coding System**: OHAIRE-V3
- **Total Behaviors Present**: {report.total_behaviors_present}

## Coding Summary
"""
        if report.primary_categories:
            content += "### Primary Behavior Categories Observed\n"
            for category in report.primary_categories:
                content += f"- {category.replace('_', ' ').title()}\n"
            content += "\n"

        content += "## Detailed Behavior Coding\n\n"
        for category_name, category_data in report.behavior_coding.items():
            content += f"### {category_name.replace('_', ' ').title()}\n\n"
            if isinstance(category_data, dict):
                for subcat_name, subcat_data in category_data.items():
                    if isinstance(subcat_data, dict):
                        content += f"#### {subcat_name.replace('_', ' ').title()}\n"
                        present = [k for k, v in subcat_data.items() if v == 1]
                        absent = [k for k, v in subcat_data.items() if v != 1]
                        if present:
                            content += "**Present (1):**\n"
                            for b in present:
                                content += f"- ✅ {b.replace('_', ' ').title()}\n"
                        if absent:
                            content += "**Absent (0):**\n"
                            for b in absent:
                                content += f"- ❌ {b.replace('_', ' ').title()}\n"
                        content += "\n"

        if report.frame_notes:
            content += "## Frame-by-Frame Notes\n\n"
            for frame in report.frame_notes:
                frame_num = frame.get('frame_number', 'N/A')
                timestamp = frame.get('timestamp', 'N/A')
                behaviors = frame.get('observed_behaviors', [])
                notes = frame.get('notes', 'No notes')
                content += f"### Frame {frame_num} - {timestamp}\n"
                if behaviors:
                    content += f"**Observed Behaviors**: {', '.join([b.replace('_', ' ').title() for b in behaviors])}\n"
                content += f"**Notes**: {notes}\n\n"

        if "error" in report.raw_vlm_output:
            content += f"## Error Information\n{report.raw_vlm_output['error']}\n"

        if report.token_usage:
            content += "## Token Usage Statistics\n\n"
            if 'input_tokens' in report.token_usage:
                content += "### Current Analysis\n"
                content += f"- Input Tokens: {report.token_usage.get('input_tokens', 0):,}\n"
                content += f"- Output Tokens: {report.token_usage.get('output_tokens', 0):,}\n"
                content += f"- Image Tokens: {report.token_usage.get('image_tokens', 0):,}\n"
                content += f"- Total Tokens: {report.token_usage.get('total_tokens', 0):,}\n\n"

            if 'cumulative_stats' in report.token_usage:
                cumulative = report.token_usage['cumulative_stats']
                content += "### Cumulative Statistics\n"
                content += f"- Total Input Tokens: {cumulative.get('total_input_tokens', 0):,}\n"
                content += f"- Total Output Tokens: {cumulative.get('total_output_tokens', 0):,}\n"
                content += f"- Total Image Tokens: {cumulative.get('total_image_tokens', 0):,}\n"
                content += f"- API Calls: {cumulative.get('api_calls', 0):,}\n\n"

            if 'cost_estimation' in report.token_usage:
                cost_est = report.token_usage['cost_estimation']
                content += "### Cost Estimation\n"
                content += f"- Input Cost: ${cost_est.get('input_cost_usd', 0):.4f}\n"
                content += f"- Output Cost: ${cost_est.get('output_cost_usd', 0):.4f}\n"
                content += f"- Image Cost: ${cost_est.get('image_cost_usd', 0):.4f}\n"
                content += f"- Total Estimated Cost: ${cost_est.get('total_cost_usd', 0):.4f}\n"
                content += f"- Note: {cost_est.get('note', '')}\n\n"

        return content

    def print_summary(self, report: OHAIREV3Report):
        """Print report summary to console"""
        print(f"\n{'='*60}")
        print(f"OHAIRE-V3 Report - {os.path.basename(report.video_path)}")
        print(f"{'='*60}")
        print(f"Analysis Time: {report.analysis_time}")
        print(f"Video Duration: {report.video_duration}")
        print(f"Total Behaviors Present: {report.total_behaviors_present}")

        if report.primary_categories:
            print("\nPrimary Behavior Categories:")
            for category in report.primary_categories:
                print(f"- {category.replace('_', ' ').title()}")
        else:
            print("\nNo behaviors detected")

        if report.behavior_coding:
            print("\nDetailed Coding Results:")
            for category_name, category_data in report.behavior_coding.items():
                if isinstance(category_data, dict):
                    behaviors = []
                    for subcat_data in category_data.values():
                        if isinstance(subcat_data, dict):
                            behaviors += [k.replace('_', ' ').title() for k, v in subcat_data.items() if v == 1]
                    if behaviors:
                        print(f"{category_name.replace('_', ' ').title()}:")
                        for b in behaviors:
                            print(f"  ✅ {b}")

        if report.token_usage:
            print("\nToken Usage Statistics:")
            if 'input_tokens' in report.token_usage:
                print("  Current Analysis:")
                print(f"    Input Tokens: {report.token_usage.get('input_tokens', 0):,}")
                print(f"    Output Tokens: {report.token_usage.get('output_tokens', 0):,}")
                print(f"    Image Tokens: {report.token_usage.get('image_tokens', 0):,}")
                print(f"    Total Tokens: {report.token_usage.get('total_tokens', 0):,}")

            if 'cumulative_stats' in report.token_usage:
                cumulative = report.token_usage['cumulative_stats']
                print("  Cumulative Statistics:")
                print(f"    Total Input Tokens: {cumulative.get('total_input_tokens', 0):,}")
                print(f"    Total Output Tokens: {cumulative.get('total_output_tokens', 0):,}")
                print(f"    Total Image Tokens: {cumulative.get('total_image_tokens', 0):,}")
                print(f"    API Calls: {cumulative.get('api_calls', 0):,}")

            if 'cost_estimation' in report.token_usage:
                print(f"  Estimated Cost: ${report.token_usage['cost_estimation'].get('total_cost_usd', 0):.4f}")

        print(f"{'='*60}\n")
