#!/usr/bin/env python3
"""
Book Summary Generator with TTS and PDF Creation
Generates a kid-friendly summary of any book using Google's Vertex AI,
converts it to speech via Orpheus TTS, and creates a colorful PDF.
"""

import os
import sys
import json
import time
import requests
from typing import Dict, Any
from dataclasses import dataclass
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import Color, HexColor
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.platypus.flowables import HRFlowable
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from google.cloud import aiplatform
from vertexai.generative_models import GenerativeModel, GenerationConfig


@dataclass
class BookInfo:
    title: str
    author: str


class BookSummaryGenerator:
    def __init__(self):
        # Initialize Vertex AI
        project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
        location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
        service_account_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        
        if not project_id:
            raise ValueError("GOOGLE_CLOUD_PROJECT environment variable is required")
        
        # Initialize Vertex AI with service account if provided
        if service_account_path:
            aiplatform.init(project=project_id, location=location, credentials=service_account_path)
        else:
            aiplatform.init(project=project_id, location=location)
        
        # Initialize the generative model
        self.model = GenerativeModel('gemini-1.5-pro')
        
        # TTS API endpoint (your Orpheus TTS service)
        self.tts_api_url = os.getenv("TTS_API_URL", "http://localhost:8000/synthesize")
        
        # Output directory
        self.output_dir = "book_summaries"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def clean_text_for_pdf(self, text: str) -> str:
        """Clean text for PDF generation by handling special characters"""
        if not text:
            return ""
        
        # Replace problematic characters
        replacements = {
            '"': '&quot;',
            "'": '&#x27;',
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '\n\n': '<br/><br/>',
            '\n': '<br/>',
            '\r': '',
            '\t': '    ',
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Remove any remaining control characters
        import re
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        
        return text.strip()
    
    def generate_summary(self, book_info: BookInfo) -> Dict[str, Any]:
        """Generate book summary using Google Gemini API"""
        print(f"📚 Generating summary for '{book_info.title}' by {book_info.author}...")
        
        prompt = f"""
        Create a simple, kid-friendly summary of the book "{book_info.title}" by {book_info.author}.
        
        Requirements:
        1. Write in a warm, engaging tone suitable for children (ages 8-12)
        2. Credit the author {book_info.author} throughout the story
        3. Keep it simple and concise - focus on the main story flow
        4. Break into 3-4 short paragraphs
        5. Make it inspiring and educational
        6. Keep it between 200-300 words (much shorter than before)
        7. Use simple language and avoid complex descriptions
        8. Escape all quotes in the text properly for JSON
        9. IMPORTANT: Add emotional expressions and sounds to make the audio more engaging:
           - Use <laugh> for happy moments
           - Use <chuckle> for gentle humor
           - Use <sigh> for tired or relieved moments
           - Use <cough> for awkward or surprising moments
           - Use <sniffle> for sad or touching moments
           - Use <groan> for frustrating or difficult moments
           - Use <yawn> for sleepy or boring moments
           - Use <gasp> for surprising or exciting moments
           - Place these expressions naturally within the text where appropriate
        
        Respond with ONLY a valid JSON object in this exact format:
        {{
            "story_summary": "The main story summary in 3-4 short paragraphs (200-300 words total). Include emotional expressions like <laugh>, <chuckle>, <sigh>, <cough>, <sniffle>, <groan>, <yawn>, <gasp> to make the audio more engaging. Make sure to escape all quotes with backslashes.",
            "key_characters": ["Character 1", "Character 2", "Character 3"],
            "main_themes": ["Theme 1", "Theme 2", "Theme 3"],
            "key_lessons": ["Lesson 1", "Lesson 2", "Lesson 3"],
            "fun_facts": ["Fact 1", "Fact 2", "Fact 3"],
            "author_highlights": "Special note about the author {book_info.author} and their writing style"
        }}
        
        CRITICAL: Return ONLY the JSON object. No markdown, no explanations, no additional text.
        """
        
        try:
            print("🔄 Using Vertex AI Gemini 1.5 Pro model...")
            
            # Generate content using Vertex AI with JSON response mode
            response = self.model.generate_content(
                prompt,
                generation_config=GenerationConfig(
                    temperature=0.7,
                    max_output_tokens=4000,
                    response_mime_type="application/json",  # Request JSON format
                )
            )
            
            # Get the response text
            content = response.text.strip()
            print(f"🔍 Raw response length: {len(content)} characters")
            print(f"🔍 First 300 chars: {content[:300]}...")
            
            # Try to extract JSON from the response
            if content.startswith("```json"):
                content = content[7:]
                if content.endswith("```"):
                    content = content[:-3]
            elif content.startswith("```"):
                content = content[3:]
                if content.endswith("```"):
                    content = content[:-3]
            
            content = content.strip()
            
            # Clean up any extra text before/after JSON
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            if start_idx != -1 and end_idx != 0:
                content = content[start_idx:end_idx]
            
            # Try direct parsing first (should work with JSON mode)
            try:
                summary_data = json.loads(content)
                print("✅ Summary generated successfully!")
                return summary_data
            except json.JSONDecodeError as e:
                print(f"⚠️ First parse attempt failed: {e}")
                print("🔄 Attempting to fix JSON formatting...")
                
                # Try to fix common JSON issues
                content = self.fix_json_content(content)
                summary_data = json.loads(content)
                print("✅ Summary generated successfully after fixing!")
                return summary_data
            
        except json.JSONDecodeError as e:
            print(f"❌ JSON parsing error: {e}")
            print(f"🔍 Content that failed to parse (first 500 chars): {content[:500]}")
            print(f"🔍 Content that failed to parse (last 500 chars): {content[-500:]}")
            
            # Try to create a fallback summary from the raw content
            print("🔄 Attempting to create fallback summary...")
            fallback_data = self.create_fallback_summary(content, book_info)
            if fallback_data:
                print("✅ Fallback summary created successfully!")
                return fallback_data
            
            return None
        except Exception as e:
            print(f"❌ Error generating summary: {e}")
            return None
    
    def fix_json_content(self, content: str) -> str:
        """Fix common JSON formatting issues"""
        import re
        
        # First, try to extract and fix the story_summary field specifically
        if '"story_summary"' in content:
            # Find the story_summary field and fix quotes within it
            start_pattern = r'"story_summary"\s*:\s*"'
            match = re.search(start_pattern, content)
            if match:
                start_pos = match.end() - 1  # Position of the opening quote
                
                # Find the end of the story_summary value
                # Look for the closing quote that's not escaped
                pos = start_pos + 1
                while pos < len(content):
                    if content[pos] == '"' and content[pos-1] != '\\':
                        # Check if this is the end of the field (followed by comma or closing brace)
                        next_chars = content[pos+1:pos+10].strip()
                        if next_chars.startswith(',') or next_chars.startswith('}'):
                            end_pos = pos
                            break
                    pos += 1
                else:
                    # If we didn't find a proper end, use the last quote
                    end_pos = content.rfind('"')
                
                if end_pos > start_pos:
                    # Extract the story_summary value
                    story_value = content[start_pos+1:end_pos]
                    
                    # Fix quotes in the story value
                    story_value = story_value.replace('"', '\\"')
                    story_value = story_value.replace('\n', '\\n').replace('\r', '\\r')
                    
                    # Replace the original story_summary value with the fixed one
                    content = content[:start_pos+1] + story_value + content[end_pos:]
        
        # Fix any remaining unescaped quotes in other string values
        # This is more careful - only fix quotes that are clearly inside string values
        content = re.sub(r'(?<!\\)"(?![,}\s]*[,}\]])', '\\"', content)
        
        # Fix any remaining issues with newlines in strings
        content = content.replace('\n', '\\n').replace('\r', '\\r')
        
        # Try to complete truncated JSON by finding the last complete field
        if not content.endswith('}'):
            # Find the last complete field
            last_comma = content.rfind(',')
            if last_comma != -1:
                # Remove incomplete field and close JSON
                content = content[:last_comma] + '}'
            else:
                # If no comma found, just close the JSON
                content = content + '}'
        
        return content
    
    def create_fallback_summary(self, content: str, book_info: BookInfo) -> Dict[str, Any]:
        """Create a fallback summary when JSON parsing fails"""
        try:
            # Extract story summary from the content using a more robust method
            story_summary = ""
            if '"story_summary"' in content:
                start = content.find('"story_summary"')
                if start != -1:
                    # Find the start of the value
                    value_start = content.find('"', start + len('"story_summary"'))
                    if value_start != -1:
                        value_start += 1  # Skip the opening quote
                        
                        # Find the end by looking for the next field or end of JSON
                        # Look for patterns like ", "key_characters" or "], "author_highlights"
                        end_patterns = [
                            '", "key_characters"',
                            '", "main_themes"', 
                            '", "key_lessons"',
                            '", "fun_facts"',
                            '", "author_highlights"',
                            '"}'
                        ]
                        
                        value_end = len(content)
                        for pattern in end_patterns:
                            pattern_pos = content.find(pattern, value_start)
                            if pattern_pos != -1 and pattern_pos < value_end:
                                value_end = pattern_pos
                        
                        if value_end > value_start:
                            story_summary = content[value_start:value_end]
                            
                            # Clean up the extracted text
                            story_summary = story_summary.replace('\\"', '"')  # Unescape quotes
                            story_summary = story_summary.replace('\\n', '\n')  # Unescape newlines
                            story_summary = story_summary.replace('\\r', '\r')  # Unescape carriage returns
            
            # If we couldn't extract the story summary, use the whole content
            if not story_summary:
                story_summary = content[:1000] + "..." if len(content) > 1000 else content
            
            # Try to extract other fields as well
            key_characters = self.extract_field_from_content(content, "key_characters", ["Main Character", "Supporting Character"])
            main_themes = self.extract_field_from_content(content, "main_themes", ["Adventure", "Growth", "Learning"])
            key_lessons = self.extract_field_from_content(content, "key_lessons", ["Be yourself", "Keep trying", "Help others"])
            fun_facts = self.extract_field_from_content(content, "fun_facts", [f"This book was written by {book_info.author}", "It's a popular children's book", "It teaches important life lessons"])
            author_highlights = self.extract_field_from_content(content, "author_highlights", f"{book_info.author} is a talented author who creates engaging stories for children.")
            
            # Create a fallback structure with emotional expressions
            fallback_data = {
                "story_summary": story_summary,
                "key_characters": key_characters,
                "main_themes": main_themes,
                "key_lessons": key_lessons,
                "fun_facts": fun_facts,
                "author_highlights": author_highlights
            }
            
            return fallback_data
            
        except Exception as e:
            print(f"❌ Failed to create fallback summary: {e}")
            return None
    
    def extract_field_from_content(self, content: str, field_name: str, default_value) -> any:
        """Extract a specific field from malformed JSON content"""
        try:
            if f'"{field_name}"' in content:
                start = content.find(f'"{field_name}"')
                if start != -1:
                    # Find the start of the value
                    value_start = content.find(':', start)
                    if value_start != -1:
                        value_start += 1
                        # Skip whitespace
                        while value_start < len(content) and content[value_start] in ' \t\n\r':
                            value_start += 1
                        
                        # Find the end of the value
                        if content[value_start] == '[':
                            # Array value
                            bracket_count = 0
                            value_end = value_start
                            while value_end < len(content):
                                if content[value_end] == '[':
                                    bracket_count += 1
                                elif content[value_end] == ']':
                                    bracket_count -= 1
                                    if bracket_count == 0:
                                        value_end += 1
                                        break
                                value_end += 1
                            
                            if value_end > value_start:
                                array_content = content[value_start:value_end]
                                # Try to parse as JSON array
                                try:
                                    return json.loads(array_content)
                                except:
                                    # If parsing fails, extract strings manually
                                    strings = []
                                    for match in re.findall(r'"([^"]*)"', array_content):
                                        strings.append(match)
                                    return strings if strings else default_value
                        else:
                            # String value
                            if content[value_start] == '"':
                                value_start += 1
                                value_end = value_start
                                while value_end < len(content):
                                    if content[value_end] == '"' and content[value_end-1] != '\\':
                                        break
                                    value_end += 1
                                
                                if value_end > value_start:
                                    return content[value_start:value_end].replace('\\"', '"')
            
            return default_value
            
        except Exception as e:
            return default_value
    
    def generate_audio(self, text: str, book_info: BookInfo) -> str:
        """Generate audio using Orpheus TTS API"""
        print("🎵 Generating audio narration...")
        
        try:
            response = requests.post(
                self.tts_api_url,
                json={
                    "text": text,
                    "voice": "tara"  # Kid-friendly voice
                },
                timeout=300  # 5 minutes timeout
            )
            
            if response.status_code == 200:
                result = response.json()
                audio_url = result.get("s3", {}).get("url")
                print(f"✅ Audio generated successfully! Duration: {result.get('audio_seconds', 0):.1f}s")
                return audio_url
            else:
                print(f"❌ TTS API error: {response.status_code} - {response.text}")
                return None
                
        except Exception as e:
            print(f"❌ Error generating audio: {e}")
            return None
    
    def create_pdf(self, book_info: BookInfo, summary_data: Dict[str, Any], audio_url: str = None) -> str:
        """Create a colorful, kid-friendly PDF"""
        print("📄 Creating colorful PDF...")
        
        # Create filename
        safe_title = "".join(c for c in book_info.title if c.isalnum() or c in (' ', '-', '_')).rstrip()
        pdf_filename = os.path.join(self.output_dir, f"{safe_title}_summary.pdf")
        
        # Create PDF document
        doc = SimpleDocTemplate(pdf_filename, pagesize=A4, topMargin=0.5*inch)
        story = []
        
        # Define colors
        colors = {
            'primary': HexColor('#FF6B6B'),      # Coral red
            'secondary': HexColor('#4ECDC4'),    # Teal
            'accent': HexColor('#45B7D1'),       # Sky blue
            'highlight': HexColor('#96CEB4'),    # Mint green
            'text': HexColor('#2C3E50'),         # Dark blue-gray
            'light': HexColor('#F8F9FA')         # Light gray
        }
        
        # Define styles
        styles = getSampleStyleSheet()
        
        # Title style
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=28,
            textColor=colors['primary'],
            alignment=TA_CENTER,
            spaceAfter=20,
            fontName='Helvetica-Bold'
        )
        
        # Author style
        author_style = ParagraphStyle(
            'CustomAuthor',
            parent=styles['Heading2'],
            fontSize=18,
            textColor=colors['secondary'],
            alignment=TA_CENTER,
            spaceAfter=30,
            fontName='Helvetica'
        )
        
        # Section header style
        section_style = ParagraphStyle(
            'CustomSection',
            parent=styles['Heading2'],
            fontSize=16,
            textColor=colors['accent'],
            spaceAfter=12,
            spaceBefore=20,
            fontName='Helvetica-Bold'
        )
        
        # Body text style
        body_style = ParagraphStyle(
            'CustomBody',
            parent=styles['Normal'],
            fontSize=12,
            textColor=colors['text'],
            alignment=TA_JUSTIFY,
            spaceAfter=12,
            spaceBefore=6,
            leading=16,  # Line spacing
            fontName='Helvetica'
        )
        
        # List item style
        list_style = ParagraphStyle(
            'CustomList',
            parent=styles['Normal'],
            fontSize=11,
            textColor=colors['text'],
            leftIndent=20,
            spaceAfter=8,
            fontName='Helvetica'
        )
        
        # Add title
        story.append(Paragraph(f"📚 {book_info.title}", title_style))
        story.append(Spacer(1, 10))
        
        # Add author
        story.append(Paragraph(f"by {book_info.author}", author_style))
        story.append(Spacer(1, 20))
        
        # Add decorative line
        story.append(HRFlowable(width="100%", thickness=2, color=colors['primary']))
        story.append(Spacer(1, 20))
        
        # Add story summary with proper formatting
        story.append(Paragraph("🌟 Story Summary", section_style))
        soy-vision-468205-g5
        # Clean and format the story summary
        story_text = self.clean_text_for_pdf(summary_data.get('story_summary', ''))
        story.append(Paragraph(story_text, body_style))
        story.append(Spacer(1, 20))
        
        # Add key characters
        story.append(Paragraph("👥 Key Characters", section_style))
        for character in summary_data.get('key_characters', []):
            clean_character = self.clean_text_for_pdf(character)
            story.append(Paragraph(f"• {clean_character}", list_style))
        story.append(Spacer(1, 20))
        
        # Add main themes
        story.append(Paragraph("🎭 Main Themes", section_style))
        for theme in summary_data.get('main_themes', []):
            clean_theme = self.clean_text_for_pdf(theme)
            story.append(Paragraph(f"• {clean_theme}", list_style))
        story.append(Spacer(1, 20))
        
        # Add key lessons
        story.append(Paragraph("💡 Key Lessons", section_style))
        for lesson in summary_data.get('key_lessons', []):
            clean_lesson = self.clean_text_for_pdf(lesson)
            story.append(Paragraph(f"• {clean_lesson}", list_style))
        story.append(Spacer(1, 20))
        
        # Add fun facts
        story.append(Paragraph("🎉 Fun Facts", section_style))
        for fact in summary_data.get('fun_facts', []):
            clean_fact = self.clean_text_for_pdf(fact)
            story.append(Paragraph(f"• {clean_fact}", list_style))
        story.append(Spacer(1, 20))
        
        # Add author highlights
        if summary_data.get('author_highlights'):
            story.append(Paragraph("✍️ About the Author", section_style))
            clean_author = self.clean_text_for_pdf(summary_data['author_highlights'])
            story.append(Paragraph(clean_author, body_style))
            story.append(Spacer(1, 20))
        
        # Add audio note if available
        if audio_url:
            story.append(Paragraph("🎵 Audio Narration", section_style))
            story.append(Paragraph(f"Listen to this summary! Audio available at: {audio_url}", body_style))
            story.append(Spacer(1, 20))
        
        # Add footer
        story.append(HRFlowable(width="100%", thickness=1, color=colors['secondary']))
        story.append(Spacer(1, 10))
        story.append(Paragraph(
            f"Generated by Book Summary Generator • {time.strftime('%B %d, %Y')}",
            ParagraphStyle('Footer', parent=styles['Normal'], fontSize=9, textColor=colors['text'], alignment=TA_CENTER)
        ))
        
        # Build PDF
        doc.build(story)
        print(f"✅ PDF created: {pdf_filename}")
        return pdf_filename
    
    def process_book(self, title: str, author: str) -> Dict[str, str]:
        """Main method to process a book and generate all outputs"""
        print(f"\n🚀 Starting book processing for '{title}' by {author}")
        print("=" * 60)
        
        book_info = BookInfo(title=title, author=author)
        results = {}
        
        # Step 1: Generate summary
        summary_data = self.generate_summary(book_info)
        if not summary_data:
            print("❌ Failed to generate summary. Exiting.")
            return results
        
        # Step 2: Generate audio
        story_text = summary_data.get('story_summary', '')
        audio_url = self.generate_audio(story_text, book_info)
        results['audio_url'] = audio_url
        
        # Step 3: Create PDF
        pdf_path = self.create_pdf(book_info, summary_data, audio_url)
        results['pdf_path'] = pdf_path
        
        # Step 4: Save summary data as JSON
        json_path = os.path.join(self.output_dir, f"{book_info.title.replace(' ', '_')}_data.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        results['json_path'] = json_path
        
        print("\n🎉 Book processing completed!")
        print("=" * 60)
        print(f"📄 PDF: {pdf_path}")
        print(f"🎵 Audio: {audio_url if audio_url else 'Not available'}")
        print(f"📊 Data: {json_path}")
        
        return results


def main():
    """Main function to run the book summary generator"""
    print("📚 Book Summary Generator with TTS and PDF Creation")
    print("=" * 60)
    
    # Check for required environment variables
    if not os.getenv("GEMINI_API_KEY"):
        print("❌ Error: GEMINI_API_KEY environment variable is required")
        print("Please set your Gemini API key: export GEMINI_API_KEY='your_key_here'")
        print("Get your API key from: https://makersuite.google.com/app/apikey")
        sys.exit(1)
    
    # Get book information from user
    if len(sys.argv) >= 3:
        title = sys.argv[1]
        author = sys.argv[2]
    else:
        title = input("📖 Enter the book title: ").strip()
        author = input("✍️ Enter the author name: ").strip()
    
    if not title or not author:
        print("❌ Error: Both title and author are required")
        sys.exit(1)
    
    # Create generator and process book
    generator = BookSummaryGenerator()
    results = generator.process_book(title, author)
    
    if results:
        print(f"\n🎊 Success! Check the 'book_summaries' folder for your files.")
    else:
        print("\n❌ Processing failed. Please check the error messages above.")


if __name__ == "__main__":
    main()
