#!/usr/bin/env python3
"""
Book Summary Generator FastAPI Application
Provides REST API endpoints for generating kid-friendly book summaries using Google's Vertex AI,
converting them to speech via Orpheus TTS, and creating colorful PDFs.
"""

import os
import sys
import json
import time
import requests
import boto3
from typing import Dict, Any, Optional
from dataclasses import dataclass
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import Color, HexColor
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image
from reportlab.platypus.flowables import HRFlowable
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from google.cloud import aiplatform
from vertexai.generative_models import GenerativeModel, GenerationConfig
from google.oauth2 import service_account
import google.auth
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
import uvicorn


@dataclass
class BookInfo:
    title: str
    author: str


class BookRequest(BaseModel):
    title: str
    author: str


class BookResponse(BaseModel):
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class BookSummaryGenerator:
    def __init__(self):
        # Initialize Vertex AI with hardcoded service account credentials
        project_id = "soy-vision-468205-g5"
        location = "us-central1"
        
        # Hardcoded service account credentials
        
        
        try:
            # Create credentials from the service account info
            credentials = service_account.Credentials.from_service_account_info(
                service_account_info,
                scopes=['https://www.googleapis.com/auth/cloud-platform']
            )
            
            # Initialize Vertex AI with the service account credentials
            aiplatform.init(project=project_id, location=location, credentials=credentials)
            print(f"✅ Vertex AI initialized successfully for project: {project_id}")
            print(f"🔐 Using service account: vertex-express@soy-vision-468205-g5.iam.gserviceaccount.com")
            
            # Initialize the generative model
            self.model = GenerativeModel('gemini-2.5-pro')
            print(f"✅ Generative model initialized successfully")
            
        except Exception as e:
            print(f"❌ Vertex AI initialization failed: {e}")
            raise e
        
        # TTS API endpoint (your Orpheus TTS service)
        self.tts_api_url = os.getenv("TTS_API_URL", "http://localhost:8000/synthesize")
        
        # S3 Configuration
        self.s3_bucket = "zoodlmes3"
        self.s3_region = "ap-south-1"
        self.s3_client = boto3.client('s3', region_name=self.s3_region)
        
        # Output directory
        self.output_dir = "book_summaries"
        os.makedirs(self.output_dir, exist_ok=True)
    
    def clean_text_for_pdf(self, text: str) -> str:
        """Clean text for PDF generation by handling special characters"""
        if not text:
            return ""
        
        # First decode HTML entities that might be in the text
        html_entities = {
            '&#x27;': "'",
            '&#39;': "'",
            '&quot;': '"',
            '&amp;': '&',
            '&lt;': '<',
            '&gt;': '>',
            '&nbsp;': ' ',
            '&apos;': "'",
        }
        
        # Decode HTML entities first
        for entity, char in html_entities.items():
            text = text.replace(entity, char)
        
        # Then replace problematic characters for PDF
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
    
    def upload_to_s3(self, file_path: str, s3_key: str) -> str:
        """Upload file to S3 and return the URL"""
        try:
            self.s3_client.upload_file(file_path, self.s3_bucket, s3_key)
            url = f"https://{self.s3_bucket}.s3.{self.s3_region}.amazonaws.com/{s3_key}"
            print(f"✅ Uploaded to S3: {url}")
            return url
        except Exception as e:
            print(f"❌ S3 upload failed: {e}")
            return None
    
    def generate_summary(self, book_info: BookInfo) -> Dict[str, Any]:
        """Generate book summary using Google Vertex AI"""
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
        """Generate audio using Orpheus TTS API and save to S3"""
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
                
                # Create S3 key for the new folder structure
                safe_title = "".join(c for c in book_info.title if c.isalnum() or c in (' ', '-', '_')).rstrip()
                s3_key = f"audio_books/{safe_title}/audio.mp3"
                
                # Download the audio file and upload to new S3 location
                if audio_url:
                    audio_response = requests.get(audio_url)
                    if audio_response.status_code == 200:
                        # Save temporarily
                        temp_audio_path = os.path.join(self.output_dir, f"{safe_title}_temp_audio.wav")
                        with open(temp_audio_path, 'wb') as f:
                            f.write(audio_response.content)
                        
                        # Upload to new S3 location
                        new_audio_url = self.upload_to_s3(temp_audio_path, s3_key)
                        
                        # Clean up temp file
                        os.remove(temp_audio_path)
                        
                        return new_audio_url if new_audio_url else audio_url
                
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
        
        # Define colors based on ZoodleMe brand colors
        colors = {
            'primary': HexColor('#58B7B0'),      # Teal-green from logo
            'secondary': HexColor('#F7B7A3'),    # Light pink/peach from logo
            'accent': HexColor('#66C2B8'),       # Lighter teal-green
            'highlight': HexColor('#F9C7B7'),    # Lighter pink/peach
            'text': HexColor('#2C3E50'),         # Dark blue-gray
            'light': HexColor('#F8F5ED')         # Cream background from logo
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
            spaceAfter=6,
            spaceBefore=8,
            fontName='Helvetica-Bold'
        )
        
        # Body text style
        body_style = ParagraphStyle(
            'CustomBody',
            parent=styles['Normal'],
            fontSize=12,
            textColor=colors['text'],
            alignment=TA_JUSTIFY,
            spaceAfter=6,
            spaceBefore=3,
            leading=14,  # Line spacing
            fontName='Helvetica'
        )
        
        # List item style
        list_style = ParagraphStyle(
            'CustomList',
            parent=styles['Normal'],
            fontSize=11,
            textColor=colors['text'],
            leftIndent=20,
            spaceAfter=4,
            fontName='Helvetica'
        )
        
        # Add ZoodleMe watermark (top right corner)
        try:
            # Try multiple possible paths for the watermark
            watermark_paths = [
                "image.png",
                os.path.join(os.getcwd(), "image.png"),
                os.path.join(os.path.dirname(__file__), "image.png")
            ]
            
            watermark_path = None
            for path in watermark_paths:
                if os.path.exists(path):
                    watermark_path = path
                    break
            
            if watermark_path:
                print(f"✅ Found watermark image: {watermark_path}")
                watermark = Image(watermark_path, width=1.5*inch, height=0.75*inch)
                watermark.hAlign = 'RIGHT'
                story.append(watermark)
                story.append(Spacer(1, 5))
                print("✅ Watermark added successfully")
            else:
                print(f"❌ Watermark image not found in any of these paths:")
                for path in watermark_paths:
                    print(f"  - {path}")
                print(f"Current directory: {os.getcwd()}")
                print(f"Files in directory: {os.listdir('.')}")
        except Exception as e:
            print(f"⚠️ Could not add watermark: {e}")
            import traceback
            traceback.print_exc()
        
        # Add title
        story.append(Paragraph(f"📚 {book_info.title}", title_style))
        story.append(Spacer(1, 5))
        
        # Add author
        story.append(Paragraph(f"by {book_info.author}", author_style))
        story.append(Spacer(1, 10))
        
        # Add decorative line
        story.append(HRFlowable(width="100%", thickness=2, color=colors['primary']))
        story.append(Spacer(1, 10))
        
        # Add main themes
        story.append(Paragraph("🎭 Main Themes", section_style))
        for theme in summary_data.get('main_themes', []):
            clean_theme = self.clean_text_for_pdf(theme)
            story.append(Paragraph(f"• {clean_theme}", list_style))
        story.append(Spacer(1, 10))
        
        # Add key lessons
        story.append(Paragraph("💡 Key Lessons", section_style))
        for lesson in summary_data.get('key_lessons', []):
            clean_lesson = self.clean_text_for_pdf(lesson)
            story.append(Paragraph(f"• {clean_lesson}", list_style))
        story.append(Spacer(1, 10))
        
        # Add fun facts
        story.append(Paragraph("🎉 Fun Facts", section_style))
        for fact in summary_data.get('fun_facts', []):
            clean_fact = self.clean_text_for_pdf(fact)
            story.append(Paragraph(f"• {clean_fact}", list_style))
        story.append(Spacer(1, 10))
        
        # Add author highlights
        if summary_data.get('author_highlights'):
            story.append(Paragraph("✍️ About the Author", section_style))
            clean_author = self.clean_text_for_pdf(summary_data['author_highlights'])
            story.append(Paragraph(clean_author, body_style))
            story.append(Spacer(1, 10))
        
        # Add audio note if available
        if audio_url:
            story.append(Paragraph("🎵 Audio Narration", section_style))
            story.append(Paragraph(f"Listen to this summary! Audio available at: {audio_url}", body_style))
        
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
        
        # Step 4: Upload PDF to S3 with new folder structure
        safe_title = "".join(c for c in book_info.title if c.isalnum() or c in (' ', '-', '_')).rstrip()
        pdf_s3_key = f"audio_books/{safe_title}/summary.pdf"
        pdf_s3_url = self.upload_to_s3(pdf_path, pdf_s3_key)
        results['pdf_s3_url'] = pdf_s3_url
        results['pdf_path'] = pdf_path
        
        # Step 5: Save summary data as JSON
        json_path = os.path.join(self.output_dir, f"{book_info.title.replace(' ', '_')}_data.json")
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(summary_data, f, indent=2, ensure_ascii=False)
        results['json_path'] = json_path
        
        print("\n🎉 Book processing completed!")
        print("=" * 60)
        print(f"📄 PDF (S3): {pdf_s3_url if pdf_s3_url else 'Upload failed'}")
        print(f"🎵 Audio (S3): {audio_url if audio_url else 'Not available'}")
        print(f"📊 Data: {json_path}")
        
        return results


# Initialize FastAPI app
app = FastAPI(
    title="Book Summary Generator API",
    description="Generate kid-friendly book summaries with TTS and PDF creation using Vertex AI",
    version="1.0.0"
)

# Initialize the generator
try:
    generator = BookSummaryGenerator()
    print("✅ Book Summary Generator initialized successfully!")
except Exception as e:
    print(f"❌ Failed to initialize Book Summary Generator: {e}")
    generator = None


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Book Summary Generator API",
        "version": "1.0.0",
        "endpoints": {
            "POST /generate": "Generate book summary with TTS and PDF",
            "GET /health": "Health check",
            "GET /docs": "API documentation"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    if generator is None:
        raise HTTPException(status_code=503, detail="Service unavailable - generator not initialized")
    
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "generator_ready": generator is not None
    }


@app.post("/generate", response_model=BookResponse)
async def generate_book_summary(book_request: BookRequest, background_tasks: BackgroundTasks):
    """Generate a complete book summary with TTS and PDF"""
    if generator is None:
        raise HTTPException(status_code=503, detail="Service unavailable - generator not initialized")
    
    try:
        # Validate input
        if not book_request.title or not book_request.author:
            raise HTTPException(status_code=400, detail="Both title and author are required")
        
        # Process the book
        results = generator.process_book(book_request.title, book_request.author)
        
        if not results:
            raise HTTPException(status_code=500, detail="Failed to generate book summary")
        
        return BookResponse(
            success=True,
            message="Book summary generated successfully!",
            data={
                "title": book_request.title,
                "author": book_request.author,
                "pdf_s3_url": results.get('pdf_s3_url'),
                "audio_s3_url": results.get('audio_url'),
                "pdf_path": results.get('pdf_path'),
                "json_path": results.get('json_path'),
                "timestamp": time.time()
            }
        )
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error in generate_book_summary: {e}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download generated files (PDF or JSON)"""
    if generator is None:
        raise HTTPException(status_code=503, detail="Service unavailable")
    
    file_path = os.path.join(generator.output_dir, filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="File not found")
    
    return FileResponse(
        path=file_path,
        filename=filename,
        media_type='application/octet-stream'
    )


@app.get("/files")
async def list_files():
    """List all generated files"""
    if generator is None:
        raise HTTPException(status_code=503, detail="Service unavailable")
    
    try:
        files = []
        for filename in os.listdir(generator.output_dir):
            file_path = os.path.join(generator.output_dir, filename)
            if os.path.isfile(file_path):
                stat = os.stat(file_path)
                files.append({
                    "filename": filename,
                    "size": stat.st_size,
                    "created": stat.st_ctime,
                    "modified": stat.st_mtime,
                    "download_url": f"/download/{filename}"
                })
        
        return {
            "files": sorted(files, key=lambda x: x["modified"], reverse=True),
            "total_files": len(files)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing files: {str(e)}")


if __name__ == "__main__":
    # Run the FastAPI server
    print("🚀 Starting Book Summary Generator API with Vertex AI")
    print("📋 Project ID: soy-vision-468205-g5")
    print("🌍 Location: us-central1")
    print("🔐 Service Account: vertex-express@soy-vision-468205-g5.iam.gserviceaccount.com")
    print("🔗 API will be available at: http://localhost:8001")
    print("📚 Interactive docs at: http://localhost:8001/docs")
    
    uvicorn.run(
        "book_summary_api:app",
        host="0.0.0.0",
        port=8001,  # Different port from TTS API
        reload=True
    )
