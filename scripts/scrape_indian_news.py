"""
Script to scrape Indian satirical and real news headlines.
Creates a dataset compatible with the existing format.
"""

import json
import requests
from bs4 import BeautifulSoup
import time
from pathlib import Path
import random

def scrape_faking_news(max_headlines=500):
    """
    Scrape satirical headlines from Faking News.
    Note: This is a basic scraper. May need adjustments based on website structure.
    """
    print("Scraping Faking News (Satirical)...")
    headlines = []
    
    # Faking News URLs - adjust based on actual site structure
    base_url = "https://www.fakingnews.firstpost.com"
    
    try:
        # Try to get recent articles
        response = requests.get(base_url, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find headlines (adjust selectors based on actual website)
            article_titles = soup.find_all(['h2', 'h3'], class_=['entry-title', 'post-title'])
            
            for title in article_titles[:max_headlines]:
                headline_text = title.get_text().strip()
                if headline_text and len(headline_text) > 10:
                    headlines.append({
                        'headline': headline_text,
                        'is_sarcastic': 1,
                        'article_link': base_url
                    })
            
            print(f"✓ Found {len(headlines)} satirical headlines from Faking News")
        else:
            print(f"⚠ Could not access Faking News (Status: {response.status_code})")
            # Return sample data for demonstration
            return get_sample_indian_satirical()
            
    except Exception as e:
        print(f"⚠ Error scraping Faking News: {e}")
        print("Using sample satirical headlines instead...")
        return get_sample_indian_satirical()
    
    return headlines


def scrape_times_of_india(max_headlines=500):
    """
    Scrape real news headlines from Times of India.
    """
    print("Scraping Times of India (Real News)...")
    headlines = []
    
    base_url = "https://timesofindia.indiatimes.com"
    
    try:
        response = requests.get(base_url, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Find headlines (adjust selectors based on actual website)
            article_titles = soup.find_all(['span', 'div'], class_=['w_tle'])
            
            for title in article_titles[:max_headlines]:
                headline_text = title.get_text().strip()
                if headline_text and len(headline_text) > 10:
                    headlines.append({
                        'headline': headline_text,
                        'is_sarcastic': 0,
                        'article_link': base_url
                    })
            
            print(f"✓ Found {len(headlines)} real news headlines from TOI")
        else:
            print(f"⚠ Could not access TOI (Status: {response.status_code})")
            return get_sample_indian_real()
            
    except Exception as e:
        print(f"⚠ Error scraping TOI: {e}")
        print("Using sample real news headlines instead...")
        return get_sample_indian_real()
    
    return headlines


def get_sample_indian_satirical():
    """Sample satirical headlines for demonstration."""
    return [
        {'headline': 'PM Modi Declares Every Day As Monday To Boost Productivity', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Mumbai Local Trains To Start Valet Parking Service', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'BCCI Announces Cricket World Cup Will Now Be Played Every Month', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Bengaluru Traffic Police Install Beds At Signals For Long Waits', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Delhi To Get Winter Only On Weekends This Year', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'RBI Launches New Currency Note Worth 786 Rupees', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Indian Railways Introduces Standing Class Tickets At 50% Discount', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'WhatsApp University Receives UGC Recognition For Spreading Knowledge', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Bollywood To Release 500 Films On Diwali Weekend', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Supreme Court Orders All Indians To Wake Up At 5 AM Daily', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Government Plans To Shift India To UTC+12 To Be Ahead Of Everyone', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'IPL Announces 20-Month Season To Keep Fans Entertained', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Mumbai Rains Achieve Guinness Record For Most Selfies Taken', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'Auto Drivers To Start Accepting Credit Cards But Add 300% Surcharge', 'is_sarcastic': 1, 'article_link': 'sample'},
        {'headline': 'IIT Graduate Discovers Formula To Convert Chai Into Petrol', 'is_sarcastic': 1, 'article_link': 'sample'},
    ]


def get_sample_indian_real():
    """Sample real news headlines for demonstration."""
    return [
        {'headline': 'India GDP Growth Exceeds Expectations In Third Quarter', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Supreme Court Hearing On Electoral Bond Case Continues', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Monsoon Season Expected To Be Normal This Year Says IMD', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'New Education Policy Implementation Progresses Across States', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Indian Space Mission Successfully Launches Communication Satellite', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Reserve Bank Keeps Interest Rates Unchanged In Latest Policy', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Government Announces New Infrastructure Projects Worth Billions', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'COVID-19 Vaccination Drive Reaches New Milestone', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Stock Markets Hit All-Time High Amid Strong Economic Data', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Parliament Session Begins With Discussion On Key Bills', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Indian Athletes Win Multiple Medals At International Championship', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'New Renewable Energy Targets Set For Coming Years', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Tech Giants Announce Major Investment Plans In India', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Agriculture Sector Shows Strong Growth This Season', 'is_sarcastic': 0, 'article_link': 'sample'},
        {'headline': 'Healthcare Infrastructure Gets Boost With New Hospitals', 'is_sarcastic': 0, 'article_link': 'sample'},
    ]


def merge_and_save(satirical, real, output_path):
    """Merge satirical and real headlines and save to JSON."""
    
    print("\n" + "="*60)
    print("MERGING AND SAVING DATASET")
    print("="*60)
    
    # Combine datasets
    all_headlines = satirical + real
    
    # Shuffle to mix satirical and real
    random.shuffle(all_headlines)
    
    # Save to JSON (line by line format like original dataset)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for item in all_headlines:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ Saved {len(all_headlines)} headlines to {output_path}")
    print(f"  Satirical: {len(satirical)} ({len(satirical)/len(all_headlines)*100:.1f}%)")
    print(f"  Real: {len(real)} ({len(real)/len(all_headlines)*100:.1f}%)")
    print("="*60)


def main():
    """Main scraping workflow."""
    
    print("\n" + "="*60)
    print("INDIAN NEWS HEADLINE SCRAPER")
    print("="*60 + "\n")
    
    # Set output path
    output_dir = Path(__file__).parent.parent / "data" / "raw"
    output_path = output_dir / "Indian_Sarcasm_Headlines.json"
    
    # Scrape satirical headlines
    satirical = scrape_faking_news(max_headlines=500)
    time.sleep(2)  # Be respectful to servers
    
    # Scrape real headlines
    real = scrape_times_of_india(max_headlines=500)
    
    # If scraping failed, use samples
    if len(satirical) < 10:
        print("\n⚠ Using sample satirical headlines for demonstration")
        satirical = get_sample_indian_satirical()
    
    if len(real) < 10:
        print("\n⚠ Using sample real headlines for demonstration")
        real = get_sample_indian_real()
    
    # Merge and save
    merge_and_save(satirical, real, output_path)
    
    print("\n✅ COMPLETE! Indian news dataset created.")
    print(f"Dataset location: {output_path}")
    print("\nNote: Web scraping may have limited results due to website structure.")
    print("Sample headlines have been included for demonstration purposes.")
    print("\nYou can now train the model with both US and Indian data!")


if __name__ == "__main__":
    main()
