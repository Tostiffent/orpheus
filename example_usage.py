#!/usr/bin/env python3
"""
Example usage of the Book Summary Generator
"""

from book_summary_generator import BookSummaryGenerator

def main():
    # Example 1: Harry Potter
    print("Example 1: Harry Potter and the Philosopher's Stone")
    generator = BookSummaryGenerator()
    results = generator.process_book(
        title="Harry Potter and the Philosopher's Stone",
        author="J.K. Rowling"
    )
    
    print("\n" + "="*60 + "\n")
    
    # Example 2: The Little Prince
    print("Example 2: The Little Prince")
    results = generator.process_book(
        title="The Little Prince",
        author="Antoine de Saint-Exupéry"
    )

if __name__ == "__main__":
    main()



