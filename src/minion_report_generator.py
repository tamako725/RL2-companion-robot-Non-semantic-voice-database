"""
Minion Video Analysis Report Generation Module
"""
import json
from datetime import datetime
from typing import Dict, List, Any
from dataclasses import dataclass
import os


@dataclass
class MinionAnalysisReport:
    video_path: str
    video_duration: str
    analysis_time: str
    clip_id: str
    action: str
    emotions: List[Dict[str, Any]]
    intent: str
    audio: str
    video_description: Dict[str, str]
    raw_vlm_output: Dict[str, Any]
    token_usage: Dict[str, Any] = None


class MinionReportGenerator:
    """Minion Video Analysis Report Generator"""

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_report(
        self,
        video_path: str,
        vlm_output: Dict[str, Any],
        video_duration: str = "unknown",
        vlm_inference_instance=None
    ) -> MinionAnalysisReport:
        """Generate a Minion analysis report"""
        analysis = vlm_output.get("analysis", {})
        video_description = vlm_output.get("video_description", {})
        clip_id = vlm_output.get("clip_id", os.path.splitext(os.path.basename(video_path))[0])
        token_usage = vlm_output.get("token_usage", {})

        if vlm_inference_instance and hasattr(vlm_inference_instance, 'get_token_stats'):
            cumulative_stats = vlm_inference_instance.get_token_stats()
            token_usage.update({
                "cumulative_stats": cumulative_stats,
                "cost_estimation": self._estimate_cost(cumulative_stats)
            })

        return MinionAnalysisReport(
            video_path=video_path,
            video_duration=video_duration,
            analysis_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            clip_id=clip_id,
            action=analysis.get("action", ""),
            emotions=analysis.get("emotion", []),
            intent=analysis.get("intent", ""),
            audio=analysis.get("audio", ""),
            video_description=video_description,
            raw_vlm_output=vlm_output,
            token_usage=token_usage
        )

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

    def save_report_json(self, report: MinionAnalysisReport, filename: str = None) -> str:
        """Save report as JSON file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{report.clip_id}_minion_analysis_{timestamp}.json"

        output_path = os.path.join(self.output_dir, filename)

        report_dict = {
            "clip_info": {
                "clip_id": report.clip_id,
                "video_path": report.video_path,
                "video_duration": report.video_duration,
                "analysis_time": report.analysis_time
            },
            "analysis": {
                "action": report.action,
                "emotions": report.emotions,
                "intent": report.intent,
                "audio": report.audio
            },
            "video_description": report.video_description,
            "token_usage": report.token_usage,
            "raw_vlm_output": report.raw_vlm_output
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report_dict, f, ensure_ascii=False, indent=2)

        return output_path

    def save_report_markdown(self, report: MinionAnalysisReport, filename: str = None) -> str:
        """Save report as Markdown file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{report.clip_id}_minion_analysis_{timestamp}.md"

        output_path = os.path.join(self.output_dir, filename)
        markdown_content = self._generate_markdown_content(report)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(markdown_content)

        return output_path

    def _generate_markdown_content(self, report: MinionAnalysisReport) -> str:
        """Generate Markdown content for the report"""
        content = f"""# Minion Video Analysis Report

## Basic Information
- **Clip ID**: {report.clip_id}
- **Video File**: {report.video_path}
- **Video Duration**: {report.video_duration}
- **Analysis Time**: {report.analysis_time}

## Analysis Results

### Action (动作)
{report.action}

### Emotions (情绪)
"""
        if report.emotions:
            for emotion in report.emotions:
                label = emotion.get("label", "Unknown")
                score = emotion.get("score", 0)
                bar_length = int(score * 20)
                bar = "█" * bar_length + "░" * (20 - bar_length)
                content += f"- **{label}**: {score:.2f} `{bar}`\n"
        else:
            content += "No emotions detected.\n"

        content += f"""
### Intent (意图/心理防御机制)
{report.intent}

### Audio (声音表现)
{report.audio}

## Video Description

### Setting
{report.video_description.get('setting', 'N/A')}

### Characters
{report.video_description.get('characters', 'N/A')}

### Main Activities
{report.video_description.get('main_activities', 'N/A')}

### Notable Events
{report.video_description.get('notable_events', 'N/A')}
"""

        if report.token_usage:
            content += "\n## Token Usage Statistics\n\n"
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

        if "error" in report.raw_vlm_output:
            content += f"## Error Information\n{report.raw_vlm_output['error']}\n"

        return content

    def print_summary(self, report: MinionAnalysisReport):
        """Print report summary to console"""
        print(f"\n{'='*60}")
        print(f"Minion Analysis Report - {report.clip_id}")
        print(f"{'='*60}")
        print(f"Analysis Time: {report.analysis_time}")
        print(f"Video Duration: {report.video_duration}")

        print("\n📋 Action:")
        print(f"  {report.action[:100]}..." if len(report.action) > 100 else f"  {report.action}")

        if report.emotions:
            print("\n🎭 Emotions:")
            for emotion in report.emotions:
                label = emotion.get("label", "Unknown")
                score = emotion.get("score", 0)
                print(f"  - {label}: {score:.2f}")

        print("\n🧠 Intent:")
        print(f"  {report.intent[:100]}..." if len(report.intent) > 100 else f"  {report.intent}")

        print("\n🔊 Audio:")
        print(f"  {report.audio[:100]}..." if len(report.audio) > 100 else f"  {report.audio}")

        if report.token_usage:
            print("\n📊 Token Usage:")
            if 'input_tokens' in report.token_usage:
                print(f"  Total Tokens: {report.token_usage.get('total_tokens', 0):,}")
            if 'cost_estimation' in report.token_usage:
                print(f"  Estimated Cost: ${report.token_usage['cost_estimation'].get('total_cost_usd', 0):.4f}")

        print(f"{'='*60}\n")
