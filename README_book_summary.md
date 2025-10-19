# 📚 Book Summary Generator with TTS and PDF Creation

A comprehensive tool that generates kid-friendly book summaries using Google's Vertex AI, converts them to speech via Orpheus TTS, and creates colorful PDFs.

## ✨ Features

- 🤖 **AI-Powered Summaries**: Uses Google's Vertex AI Gemini 1.5 Pro model for intelligent book analysis
- 🎵 **Text-to-Speech**: Converts summaries to audio using your Orpheus TTS API
- 🎭 **Emotional Expressions**: Includes <laugh>, <chuckle>, <sigh>, <gasp> and other sounds for engaging audio
- 📄 **Colorful PDFs**: Creates kid-friendly, colorful PDFs with emojis and engaging formatting
- 👥 **Character Analysis**: Identifies key characters, themes, and lessons
- 🎉 **Fun Facts**: Includes interesting facts about the book and author
- ✍️ **Author Credits**: Properly credits the author throughout the content

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements_book_summary.txt
```

### 2. Set Environment Variables

#### For Local Development:
```bash
# Optional: Your TTS API URL (defaults to localhost:8000)
export TTS_API_URL="http://localhost:8000/synthesize"
```

**Note**: Google Cloud credentials are hardcoded in the application:
- **Project ID**: `soy-vision-468205-g5`
- **Location**: `us-central1`

#### For AWS Deployment:
```bash
# Your TTS API URL (update for your AWS deployment)
export TTS_API_URL="https://your-aws-domain.com/synthesize"
```

**Note**: Google Cloud credentials are hardcoded in the application, so no additional environment variables are needed for Vertex AI.

### 3. Run the Generator

#### Option A: Command Line Interface
```bash
# Interactive mode
python book_summary_generator.py

# Command line mode
python book_summary_generator.py "Harry Potter and the Philosopher's Stone" "J.K. Rowling"
```

#### Option B: FastAPI Web Service
```bash
# Start the API server
python book_summary_api.py

# The API will be available at http://localhost:8001
# Visit http://localhost:8001/docs for interactive API documentation
```

#### Option C: Test the API
```bash
# Run the test script
python test_book_api.py
```

## 🔌 FastAPI Endpoints

### Available Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | API information and available endpoints |
| `GET` | `/health` | Health check |
| `POST` | `/generate` | Generate book summary with TTS and PDF |
| `GET` | `/files` | List all generated files |
| `GET` | `/download/{filename}` | Download a specific file |
| `GET` | `/docs` | Interactive API documentation (Swagger UI) |

### Example API Usage

#### Generate Book Summary
```bash
curl -X POST "http://localhost:8001/generate" \
     -H "Content-Type: application/json" \
     -d '{
       "title": "The Very Hungry Caterpillar",
       "author": "Eric Carle"
     }'
```

#### List Generated Files
```bash
curl -X GET "http://localhost:8001/files"
```

#### Download a File
```bash
curl -X GET "http://localhost:8001/download/The_Very_Hungry_Caterpillar_summary.pdf" \
     --output summary.pdf
```

### Response Format

#### Successful Generation Response
```json
{
  "success": true,
  "message": "Book summary generated successfully!",
  "data": {
    "title": "The Very Hungry Caterpillar",
    "author": "Eric Carle",
    "pdf_path": "book_summaries/The Very Hungry Caterpillar_summary.pdf",
    "audio_url": "https://s3.amazonaws.com/bucket/audio_file.wav",
    "json_path": "book_summaries/The_Very_Hungry_Caterpillar_data.json",
    "timestamp": 1703123456.789
  }
}
```

#### Error Response
```json
{
  "success": false,
  "message": "Error message",
  "error": "Detailed error information"
}
```

## 🚀 AWS Deployment Guide

### Prerequisites

1. **Google Cloud Setup:**
   ```bash
   # The application uses hardcoded credentials for project: soy-vision-468205-g5
   # Make sure Vertex AI API is enabled in your project
   gcloud config set project soy-vision-468205-g5
   gcloud services enable aiplatform.googleapis.com
   ```

2. **AWS Setup:**
   - EC2 instance or ECS/Lambda deployment
   - S3 bucket for storing generated files
   - IAM roles with appropriate permissions

### Deployment Options

#### Option A: EC2 Instance
```bash
# Set environment variables on EC2 (credentials are hardcoded)
export TTS_API_URL="http://localhost:8000/synthesize"  # If TTS is on same instance
```

#### Option B: Docker Container
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements_book_summary.txt .
RUN pip install -r requirements_book_summary.txt

COPY . .

# Set environment variables (credentials are hardcoded)
ENV TTS_API_URL=http://localhost:8000/synthesize

CMD ["python", "book_summary_api.py"]
```

#### Option C: AWS Lambda (Serverless)
```python
# For Lambda, credentials are hardcoded so no additional setup needed
import json
import os

def lambda_handler(event, context):
    # Your existing code here - credentials are hardcoded
    generator = BookSummaryGenerator()
    # ... rest of your logic
```

### Security Best Practices

1. **Credentials are hardcoded for simplicity** - in production, consider using environment variables or AWS Secrets Manager
2. **Use AWS Secrets Manager or Parameter Store for sensitive data** if you need to change credentials later
3. **Use IAM roles when possible instead of access keys**
4. **Limit service account permissions to minimum required**
5. **Monitor API usage and costs** in Google Cloud Console

## 📖 Usage Examples

### Basic Usage
```python
from book_summary_generator import BookSummaryGenerator

generator = BookSummaryGenerator()
results = generator.process_book(
    title="The Little Prince",
    author="Antoine de Saint-Exupéry"
)
```

### What You Get

For each book, the generator creates:

1. **📄 Colorful PDF** (`book_summaries/Book_Title_summary.pdf`)
   - Kid-friendly formatting with emojis
   - Story summary (800-1200 words)
   - Key characters, themes, and lessons
   - Fun facts and author highlights
   - Audio narration link (if available)

2. **🎵 Audio Narration** (uploaded to S3)
   - High-quality TTS using Orpheus
   - Kid-friendly voice (Tara)
   - S3 URL for easy access

3. **📊 JSON Data** (`book_summaries/Book_Title_data.json`)
   - Structured data for further processing
   - All summary components in machine-readable format

## 🎨 PDF Features

- **Colorful Design**: Coral red, teal, sky blue, and mint green color scheme
- **Kid-Friendly Layout**: Large fonts, emojis, and engaging formatting
- **Structured Content**: Clear sections for different types of information
- **Professional Quality**: High-resolution, print-ready PDFs

## 🎭 Audio Enhancement Features

The summaries include emotional expressions and sounds to make the audio narration more engaging:

- **<laugh>** - For happy and joyful moments
- **<chuckle>** - For gentle humor and light-hearted moments
- **<sigh>** - For tired, relieved, or contemplative moments
- **<cough>** - For awkward or surprising situations
- **<sniffle>** - For sad or touching emotional moments
- **<groan>** - For frustrating or difficult situations
- **<yawn>** - For sleepy or boring moments
- **<gasp>** - For surprising or exciting revelations

These expressions are naturally integrated into the story text and will be pronounced by the TTS system, making the audio much more dynamic and engaging for children.

## 🔧 Configuration

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GEMINI_API_KEY` | Yes | - | Your Google Gemini API key for AI summarization |
| `TTS_API_URL` | No | `http://localhost:8000/synthesize` | Your Orpheus TTS API endpoint |

### Customization

You can modify the script to:
- Change PDF colors and styling
- Adjust summary length and tone
- Use different TTS voices
- Add more content sections

## 📁 Output Structure

```
book_summaries/
├── Harry_Potter_summary.pdf
├── Harry_Potter_data.json
├── Little_Prince_summary.pdf
├── Little_Prince_data.json
└── ...
```

## 🛠️ Troubleshooting

### Common Issues

1. **Gemini API Error**: Make sure your `GEMINI_API_KEY` is valid and has sufficient quota
2. **TTS API Error**: Ensure your Orpheus TTS service is running on the specified URL
3. **PDF Generation Error**: Check that `reportlab` is properly installed
4. **JSON Parsing Error**: The AI might return malformed JSON; the script will show the error

### Getting Help

- Check the console output for detailed error messages
- Ensure all dependencies are installed correctly
- Verify your API keys and service URLs

## 🎯 Example Output

The generator creates summaries like this:

> **🌟 Story Summary**
> 
> In "Harry Potter and the Philosopher's Stone" by J.K. Rowling, we meet Harry, a young boy who discovers he's a wizard! J.K. Rowling masterfully weaves a tale of friendship, courage, and the power of love as Harry navigates his first year at Hogwarts School of Witchcraft and Wizardry...

> **👥 Key Characters**
> • Harry Potter - The Boy Who Lived
> • Hermione Granger - Brilliant witch and loyal friend
> • Ron Weasley - Harry's best friend with a big heart

> **💡 Key Lessons**
> • True friendship is more valuable than gold
> • Courage comes in many forms
> • Love is the most powerful magic of all

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the book summary generator!
