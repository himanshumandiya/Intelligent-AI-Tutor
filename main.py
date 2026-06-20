# main.py
import os
from document_processing import DocumentProcessor
from user_view import QueryProcessor
from response_generation import ResponseGenerator

def main():
    print("=" * 60)
    print("         INTELLIGENT AI TUTOR v3.0")
    print("    Knowledge-Aware Learning System")
    print("=" * 60)

    # Get user ID for personalized tracking
    user_id = input("\nEnter your name: ").strip()
    if not user_id:
        user_id = "student"
    
    print(f"\nWelcome {user_id}! I'm your personal AI tutor.")
    
    # Generate embeddings if they don't exist
    if not os.path.exists("embeddings.joblib"):
        print("\nFirst time setup: Processing your PDF...")
        try:
            processor = DocumentProcessor(pdf_path="pdf_files.pdf")
            processor.process_document()
            print("Setup complete!\n")
        except Exception as e:
            print(f"Could not process PDF: {e}")
            print("Continuing with general knowledge mode...\n")
    else:
        print("\nLoading your learning data...\n")
    
    query_processor = QueryProcessor()
    responder = ResponseGenerator(user_id=user_id)
    
    # Show available commands
    print("\n" + "=" * 60)
    print("Available Commands:")
    print("   - 'summary' : See your learning progress")
    print("   - 'quiz'    : Take a personalized quiz")
    print("   - 'level'   : Check your current level")
    print("   - 'exit'    : Save and quit")
    print("=" * 60)
    
    while True:
        print("\n" + "=" * 60)
        
        # Get user input
        user_query = input("\nAsk me anything about Machine Learning: ").strip()
        
        # Handle commands
        if user_query.lower() == "exit":
            print("\nGoodbye! Your progress has been saved.")
            print(responder.get_student_summary())
            print("\nKeep learning and come back anytime!")
            break
        
        elif user_query.lower() == "summary":
            print(responder.get_student_summary())
            continue
        
        elif user_query.lower() == "quiz":
            print(responder.generate_quiz())
            continue
        
        elif user_query.lower() == "level":
            mastery = responder.knowledge_tracker.get_mastery_summary()
            print(f"\nYour Current Level: {mastery['recommended_level'].upper()}")
            print(f"Overall Mastery: {mastery['overall_mastery']*100:.1f}%")
            print(f"Next Topic: {mastery['next_concept'] or 'Keep asking questions!'}")
            continue
        
        # Normal question answering
        try:
            # Get recommended level from knowledge tracker
            level = responder.knowledge_tracker.get_recommended_level()
            
            # Generate response
            response = responder.respond_to_user(user_query, level)
            
            # Display response
            print("\n" + "=" * 60)
            print("AI TUTOR RESPONSE")
            print("=" * 60)
            print(f"\n{response}")
            print("\n" + "=" * 60)
            
            # Ask for feedback to improve learning
            print("\nQuick Feedback (helps me teach you better):")
            helpful = input("Was this answer helpful? (yes/no/partially): ").strip().lower()
            
            if helpful == "yes":
                responder.update_knowledge_from_feedback(user_query, response, was_helpful=True)
                print(" Great! I'll remember this for future responses.")
            elif helpful == "no":
                responder.update_knowledge_from_feedback(user_query, response, was_helpful=False)
                print(" Thanks for the feedback! I'll try a different approach next time.")
            else:
                print(" Thanks for your feedback!")
                
        except Exception as e:
            print(f"\n Error: {e}")
            print("Please try asking your question again.")

if __name__ == "__main__":
    main()