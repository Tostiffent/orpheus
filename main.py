from typing import Optional, List, Dict, Any
import json
import os
import io
import uuid
import time
import wave
import re
import numpy as np
import csv
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import pandas as pd

import boto3
from fastapi import FastAPI, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from orpheus_tts import OrpheusModel
from google.cloud import aiplatform
from vertexai.generative_models import GenerativeModel, GenerationConfig
from google.oauth2 import service_account


app = FastAPI()

# Service account credentials for Google Cloud Vertex AI



class SynthesizeRequest(BaseModel):
   # Either provide text (legacy TTS) or provide title+author (book summary flow)
   text: Optional[str] = None
   title: Optional[str] = None
   author: Optional[str] = None
   prompt: Optional[str] = None
   voice: Optional[str] = "tara"


class BatchJobStatus(BaseModel):
   job_id: str
   status: str  # "processing", "completed", "failed"
   total_books: int
   completed_books: int
   failed_books: int
   results: List[Dict[str, Any]]
   started_at: str
   completed_at: Optional[str] = None


_model: Optional[OrpheusModel] = None
_vertex_model: Optional[GenerativeModel] = None

# Global storage for batch job statuses
_batch_jobs: Dict[str, BatchJobStatus] = {}


def _get_model() -> OrpheusModel:
   global _model
   if _model is None:
      try:
         _model = OrpheusModel(
            model_name="canopylabs/orpheus-3b-0.1-ft",
            max_model_len=4096,  # Set to fit within KV cache limit (51040)
            dtype="float16",
         )
         print("✅ Orpheus TTS model initialized successfully")
      except Exception as e:
         print(f"❌ Failed to initialize Orpheus TTS model: {e}")
         raise e
   return _model




def _get_vertex_model() -> GenerativeModel:
   global _vertex_model
   if _vertex_model is None:
      # Initialize Vertex AI with hardcoded service account credentials (mirrors book_summary_api.py)
      project_id = "soy-vision-468205-g5"
      location = "us-central1"
      
      credentials = service_account.Credentials.from_service_account_info(
         service_account_info,
         scopes=['https://www.googleapis.com/auth/cloud-platform']
      )
      aiplatform.init(project=project_id, location=location, credentials=credentials)
      _vertex_model = GenerativeModel('gemini-2.5-pro')
   return _vertex_model


def _fix_json_content(content: str) -> str:
   import re as _re
   if '"story_summary"' in content:
      start_pattern = r'"story_summary"\s*:\s*"'
      match = _re.search(start_pattern, content)
      if match:
         start_pos = match.end() - 1
         pos = start_pos + 1
         while pos < len(content):
            if content[pos] == '"' and content[pos-1] != '\\':
               next_chars = content[pos+1:pos+10].strip()
               if next_chars.startswith(',') or next_chars.startswith('}'):
                  end_pos = pos
                  break
            pos += 1
         else:
            end_pos = content.rfind('"')
         if end_pos > start_pos:
            story_value = content[start_pos+1:end_pos]
            story_value = story_value.replace('"', '\\"')
            story_value = story_value.replace('\n', '\\n').replace('\r', '\\r')
            content = content[:start_pos+1] + story_value + content[end_pos:]
   content = _re.sub(r'(?<!\\)"(?![,}\s]*[,}\]])', '\\"', content)
   content = content.replace('\n', '\\n').replace('\r', '\\r')
   if not content.endswith('}'):
      last_comma = content.rfind(',')
      if last_comma != -1:
         content = content[:last_comma] + '}'
      else:
         content = content + '}'
   return content


def _generate_summary_text(title: str, author: str, prompt_override: Optional[str]) -> Optional[str]:
   model = _get_vertex_model()
   if prompt_override:
      try:
         prompt = prompt_override.format(title=title, author=author)
      except Exception:
         prompt = prompt_override
   else:
      prompt = f"""
      Create a simple, kid-friendly summary of the book "{title}" by {author}.
      
      Requirements:
      1. Write in a warm, engaging tone suitable for children (ages 8-12)
      2. Credit the author {author} throughout the story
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
          "author_highlights": "Special note about the author {author} and their writing style"
      }}
      
      CRITICAL: Return ONLY the JSON object. No markdown, no explanations, no additional text.
      """
   try:
      response = model.generate_content(
         prompt,
         generation_config=GenerationConfig(
            temperature=0.7,
            max_output_tokens=4000,
            response_mime_type="application/json",
         )
      )
      content = response.text.strip()
      if content.startswith("```json"):
         content = content[7:]
         if content.endswith("```"):
            content = content[:-3]
      elif content.startswith("```"):
         content = content[3:]
         if content.endswith("```"):
            content = content[:-3]
      content = content.strip()
      start_idx = content.find('{')
      end_idx = content.rfind('}') + 1
      if start_idx != -1 and end_idx != 0:
         content = content[start_idx:end_idx]
      try:
         data = json.loads(content)
      except json.JSONDecodeError:
         data = json.loads(_fix_json_content(content))
      story = data.get("story_summary")
      if isinstance(story, str) and story.strip():
         return story.strip()
      return None
   except Exception as e:
      print(f"❌ Error generating summary text: {e}")
      return None


def _chunk_text(text: str, max_chunk_size: int = 80) -> List[str]:
   """Split text into extremely small chunks for ultra-smooth audio generation."""
   if len(text) <= max_chunk_size:
      return [text]
   
   # Split by sentences first
   sentences = re.split(r'(?<=[.!?])\s+', text)
   chunks = []
   current_chunk = ""
   
   for sentence in sentences:
      sentence = sentence.strip()
      if not sentence:
         continue
         
      # If sentence itself is too long, split by words
      if len(sentence) > max_chunk_size:
         # Add current chunk if it has content
         if current_chunk.strip():
            chunks.append(current_chunk.strip())
            current_chunk = ""
         
         # Split long sentence by words
         words = sentence.split()
         temp_chunk = ""
         for word in words:
            if len(temp_chunk) + len(word) + 1 > max_chunk_size and temp_chunk:
               chunks.append(temp_chunk.strip())
               temp_chunk = word
            else:
               temp_chunk += " " + word if temp_chunk else word
         
         # Add remaining words as current chunk
         current_chunk = temp_chunk
      else:
         # If adding this sentence would exceed max_chunk_size, start a new chunk
         if len(current_chunk) + len(sentence) + 1 > max_chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
         else:
            current_chunk += " " + sentence if current_chunk else sentence
   
   # Add the last chunk if it has content
   if current_chunk.strip():
      chunks.append(current_chunk.strip())
   
   # Final pass: split any remaining chunks that are still too long
   final_chunks = []
   for chunk in chunks:
      if len(chunk) <= max_chunk_size:
         final_chunks.append(chunk)
      else:
         # Split by words
         words = chunk.split()
         temp_chunk = ""
         for word in words:
            if len(temp_chunk) + len(word) + 1 > max_chunk_size and temp_chunk:
               final_chunks.append(temp_chunk.strip())
               temp_chunk = word
            else:
               temp_chunk += " " + word if temp_chunk else word
         if temp_chunk.strip():
            final_chunks.append(temp_chunk.strip())
   
   return final_chunks


def _apply_crossfade(audio1: np.ndarray, audio2: np.ndarray, crossfade_ms: int = 50, sample_rate: int = 24000) -> np.ndarray:
   """Apply smooth 50ms crossfade between two audio segments."""
   crossfade_samples = int(crossfade_ms * sample_rate / 1000)
   
   if len(audio1) < crossfade_samples or len(audio2) < crossfade_samples:
      # If either segment is too short, just concatenate
      return np.concatenate([audio1, audio2])
   
   # Create fade curves (linear fade out/in)
   fade_out = np.linspace(1.0, 0.0, crossfade_samples)
   fade_in = np.linspace(0.0, 1.0, crossfade_samples)
   
   # Apply crossfade
   audio1_faded = audio1[-crossfade_samples:] * fade_out
   audio2_faded = audio2[:crossfade_samples] * fade_in
   
   # Combine: audio1 (without last crossfade samples) + crossfaded section + audio2 (without first crossfade samples)
   result = np.concatenate([
      audio1[:-crossfade_samples],
      audio1_faded + audio2_faded,
      audio2[crossfade_samples:]
   ])
   
   return result


def _synthesize_single_chunk(text: str, voice: str) -> np.ndarray:
   """Generate audio for a single text chunk and return as numpy array."""
   model = _get_model()
   syn_tokens = model.generate_speech(prompt=text, voice=voice)
   
   # Collect all audio chunks into bytes
   audio_bytes = b''
   for audio_chunk in syn_tokens:
      audio_bytes += audio_chunk
   
   # Convert bytes to numpy array (16-bit PCM)
   audio_array = np.frombuffer(audio_bytes, dtype=np.int16)
   return audio_array


def _synthesize_wav_bytes(text: str, voice: str) -> tuple[bytes, float, float]:
    model = _get_model()
    start_time = time.monotonic()
    
    # Debug: Log text length
    print(f"Generating speech for text length: {len(text)} characters")
    print(f"Text preview: {text[:100]}...")
    
    # Check if text needs chunking (EXTREMELY aggressive for ultra-smooth audio)
    if len(text) > 80:
        print(f"Text exceeds 80 chars, chunking into segments...")
        text_chunks = _chunk_text(text, max_chunk_size=80)
        print(f"Split into {len(text_chunks)} chunks")
        
        # Process each chunk and collect audio segments
        audio_segments = []
        for i, chunk in enumerate(text_chunks, 1):
            # Rough token estimation (1 token ≈ 4 characters for English)
            estimated_tokens = len(chunk) // 4
            print(f"Processing chunk {i}/{len(text_chunks)} ({len(chunk)} chars, ~{estimated_tokens} tokens)...")
            print(f"  Chunk content: {chunk[:50]}...")
            if estimated_tokens > 150:  # Leave buffer for 4096 limit
                print(f"  WARNING: Chunk may be too long for 4096-token limit!")
            
            audio_segment = _synthesize_single_chunk(chunk, voice)
            audio_segments.append(audio_segment)
            chunk_duration = len(audio_segment) / 24000.0
            print(f"  Chunk {i} generated: {chunk_duration:.2f}s audio")
        
        # Stitch segments together with EXTRA long crossfade for ultra-smooth transitions
        print(f"Stitching {len(audio_segments)} segments with 200ms crossfades...")
        combined_audio = audio_segments[0]
        for i in range(1, len(audio_segments)):
            combined_audio = _apply_crossfade(combined_audio, audio_segments[i], crossfade_ms=200)
            print(f"  Stitched segment {i+1}/{len(audio_segments)}")
        
        final_audio = combined_audio
    else:
        # Single chunk processing
        print("Processing as single chunk...")
        final_audio = _synthesize_single_chunk(text, voice)
    
    # Convert numpy array back to bytes and write to WAV
    audio_bytes = final_audio.astype(np.int16).tobytes()
    
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(audio_bytes)
    
    duration_seconds = len(final_audio) / 24000.0
    generation_seconds = time.monotonic() - start_time
    
    # Debug: Log final results
    print(f"Final: {duration_seconds:.2f}s audio generated in {generation_seconds:.2f}s")
    
    return buffer.getvalue(), duration_seconds, generation_seconds


def _upload_to_s3(wav_bytes: bytes) -> dict:
   # Defaults to requested bucket/prefix; env vars can override
   bucket = os.environ.get("S3_BUCKET", "zoodlmes3")
   prefix = os.environ.get("S3_PREFIX", "audio_books")
   region = os.environ.get("AWS_REGION", "ap-south-1")

   if not bucket:
      raise HTTPException(status_code=500, detail="S3_BUCKET environment variable is required")

   key = f"{prefix.rstrip('/') + '/' if prefix else ''}{uuid.uuid4().hex}.wav"

   s3_client_kwargs = {}
   if region:
      s3_client_kwargs["region_name"] = region
   s3 = boto3.client("s3", **s3_client_kwargs)

   s3.put_object(Bucket=bucket, Key=key, Body=wav_bytes, ContentType="audio/wav")

   if not region:
      try:
         region = s3.get_bucket_location(Bucket=bucket).get("LocationConstraint") or "us-east-1"
      except Exception:
         region = "us-east-1"

   url = f"https://{bucket}.s3.{region}.amazonaws.com/{key}" if region != "us-east-1" else f"https://{bucket}.s3.amazonaws.com/{key}"
   return {"bucket": bucket, "key": key, "url": url}


def _process_single_book(title: str, author: str, voice: str, job_id: str) -> Dict[str, Any]:
   """Process a single book and return result."""
   try:
      print(f"📚 Processing: {title} by {author}")
      
      # Generate summary
      summary_text = _generate_summary_text(title, author, None)
      if not summary_text:
         return {
            "title": title,
            "author": author,
            "status": "failed",
            "error": "Failed to generate summary text"
         }
      
      # Synthesize audio
      wav_bytes, audio_seconds, generation_seconds = _synthesize_wav_bytes(summary_text, voice)
      s3_info = _upload_to_s3(wav_bytes)
      
      result = {
         "title": title,
         "author": author,
         "status": "completed",
         "voice": voice,
         "audio_seconds": round(audio_seconds, 2),
         "generation_seconds": round(generation_seconds, 2),
         "s3": s3_info
      }
      
      print(f"✅ Completed: {title} by {author}")
      return result
      
   except Exception as e:
      print(f"❌ Failed: {title} by {author} - {e}")
      return {
         "title": title,
         "author": author,
         "status": "failed",
         "error": str(e)
      }


def _process_batch_books(books: List[Dict[str, str]], voice: str, job_id: str):
   """Process multiple books in background."""
   global _batch_jobs
   
   job = _batch_jobs[job_id]
   job.status = "processing"
   
   print(f"🚀 Starting batch processing for {len(books)} books")
   
   for i, book in enumerate(books):
      title = book.get("title", "").strip()
      author = book.get("author", "").strip()
      
      if not title or not author:
         result = {
            "title": title or "Unknown",
            "author": author or "Unknown", 
            "status": "failed",
            "error": "Missing title or author"
         }
         job.failed_books += 1
      else:
         result = _process_single_book(title, author, voice, job_id)
         if result["status"] == "completed":
            job.completed_books += 1
         else:
            job.failed_books += 1
      
      job.results.append(result)
      print(f"📊 Progress: {i+1}/{len(books)} - Completed: {job.completed_books}, Failed: {job.failed_books}")
   
   # Mark job as completed
   job.status = "completed"
   job.completed_at = datetime.now().isoformat()
   print(f"🎉 Batch processing completed! {job.completed_books} successful, {job.failed_books} failed")


def _parse_file_content(file_content: bytes, filename: str) -> List[Dict[str, str]]:
   """Parse CSV or Excel file content and return list of book dictionaries."""
   books = []
   
   # Check file extension
   if filename.lower().endswith(('.xlsx', '.xls')):
      # Handle Excel files
      try:
         df = pd.read_excel(io.BytesIO(file_content))
         for _, row in df.iterrows():
            # Handle different possible column names
            title = row.get("title") or row.get("Title") or row.get("book") or row.get("Book") or row.get("name") or row.get("Name")
            author = row.get("author") or row.get("Author") or row.get("writer") or row.get("Writer")
            
            if pd.notna(title) and pd.notna(author) and str(title).strip() and str(author).strip():
               books.append({"title": str(title).strip(), "author": str(author).strip()})
      except Exception as e:
         raise HTTPException(status_code=400, detail=f"Failed to parse Excel file: {str(e)}")
   
   else:
      # Handle CSV files
      try:
         csv_content = file_content.decode('utf-8-sig')  # Handle BOM
         print(f"📄 CSV Content: {repr(csv_content[:200])}")  # Debug: show first 200 chars
         
         csv_reader = csv.DictReader(io.StringIO(csv_content))
         
         for i, row in enumerate(csv_reader):
            print(f"📋 Row {i}: {row}")  # Debug: show each row
            
            # Handle different possible column names
            title = row.get("title") or row.get("Title") or row.get("book") or row.get("Book") or row.get("name") or row.get("Name")
            author = row.get("author") or row.get("Author") or row.get("writer") or row.get("Writer")
            
            print(f"🔍 Extracted - Title: '{title}', Author: '{author}'")  # Debug: show extracted values
            
            # Check if both title and author are not empty/None
            if title and author and str(title).strip() and str(author).strip():
               books.append({"title": str(title).strip(), "author": str(author).strip()})
               print(f"✅ Added book: {title} by {author}")
            else:
               print(f"❌ Skipped row {i}: empty title or author")
               
      except UnicodeDecodeError:
         # Try with different encodings
         for encoding in ['utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']:
            try:
               csv_content = file_content.decode(encoding)
               csv_reader = csv.DictReader(io.StringIO(csv_content))
               
               for row in csv_reader:
                  title = row.get("title") or row.get("Title") or row.get("book") or row.get("Book") or row.get("name") or row.get("Name")
                  author = row.get("author") or row.get("Author") or row.get("writer") or row.get("Writer")
                  
                  if title and author and str(title).strip() and str(author).strip():
                     books.append({"title": str(title).strip(), "author": str(author).strip()})
               break
            except UnicodeDecodeError:
               continue
         else:
            raise HTTPException(status_code=400, detail="Failed to decode file. Please ensure it's a valid CSV or Excel file.")
   
   print(f"📚 Total books parsed: {len(books)}")
   return books


@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
   voice = req.voice or "tara"

   # If title and author are provided, generate summary then synthesize
   if (req.title and req.author) and not req.text:
      title = (req.title or "").strip()
      author = (req.author or "").strip()
      if not title or not author:
         raise HTTPException(status_code=400, detail="'title' and 'author' must be non-empty strings")
      summary_text = _generate_summary_text(title, author, req.prompt)
      if not summary_text:
         raise HTTPException(status_code=500, detail="Failed to generate summary text")
      try:
         wav_bytes, audio_seconds, generation_seconds = _synthesize_wav_bytes(summary_text, voice)
         s3_info = _upload_to_s3(wav_bytes)
      except HTTPException:
         raise
      except Exception as e:
         raise HTTPException(status_code=500, detail=f"Synthesis failed: {e}")
      return {
         "mode": "book_summary",
         "title": title,
         "author": author,
         "voice": voice,
         "audio_seconds": round(audio_seconds, 2),
         "generation_seconds": round(generation_seconds, 2),
         "s3": s3_info,
      }

   # Legacy behavior: synthesize arbitrary provided text
   text = (req.text or "").strip()
   if not text:
      raise HTTPException(status_code=400, detail="Provide either 'text' or both 'title' and 'author'")
   try:
      wav_bytes, audio_seconds, generation_seconds = _synthesize_wav_bytes(text, voice)
      s3_info = _upload_to_s3(wav_bytes)
   except HTTPException:
      raise
   except Exception as e:
      raise HTTPException(status_code=500, detail=f"Synthesis failed: {e}")
   return {
      "mode": "tts",
      "voice": voice,
      "audio_seconds": round(audio_seconds, 2),
      "generation_seconds": round(generation_seconds, 2),
      "s3": s3_info,
   }


@app.post("/synthesize/batch")
async def synthesize_batch(
   background_tasks: BackgroundTasks,
   csv_file: UploadFile = File(...),
   voice: str = "tara"
):
   """Upload CSV file and start batch processing of audiobooks."""
   global _batch_jobs
   
   # Generate unique job ID
   job_id = str(uuid.uuid4())
   
   try:
      # Read and parse file (CSV or Excel)
      file_content = await csv_file.read()
      
      books = _parse_file_content(file_content, csv_file.filename)
      
      if not books:
         raise HTTPException(status_code=400, detail="No valid books found in file. Ensure file has 'title' and 'author' columns.")
      
      # Create job status
      job_status = BatchJobStatus(
         job_id=job_id,
         status="pending",
         total_books=len(books),
         completed_books=0,
         failed_books=0,
         results=[],
         started_at=datetime.now().isoformat()
      )
      
      _batch_jobs[job_id] = job_status
      
      # Start background processing
      background_tasks.add_task(_process_batch_books, books, voice, job_id)
      
      return {
         "message": "Batch processing started",
         "job_id": job_id,
         "total_books": len(books),
         "status_url": f"/batch/status/{job_id}"
      }
      
   except Exception as e:
      raise HTTPException(status_code=500, detail=f"Failed to process CSV: {str(e)}")


@app.get("/batch/status/{job_id}")
def get_batch_status(job_id: str):
   """Get the status of a batch processing job."""
   global _batch_jobs
   
   if job_id not in _batch_jobs:
      raise HTTPException(status_code=404, detail="Job not found")
   
   job = _batch_jobs[job_id]
   return job


@app.get("/batch/jobs")
def list_batch_jobs():
   """List all batch processing jobs."""
   global _batch_jobs
   
   return {
      "jobs": list(_batch_jobs.values()),
      "total_jobs": len(_batch_jobs)
   }


if __name__ == "__main__":
   import uvicorn
   uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))