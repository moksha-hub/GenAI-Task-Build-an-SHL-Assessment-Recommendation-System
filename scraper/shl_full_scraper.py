
import requests
from bs4 import BeautifulSoup
import json
import time
import os

def scrape_shl_type(p_type):
    assessments = []
    page = 1
    base_url = f"https://www.shl.com/solutions/products/product-catalog/?type={p_type}"
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Referer': 'https://www.shl.com/'
    }

    while True:
        url = base_url if page == 1 else f"{base_url}&pg={page}"
        print(f"  Fetching Page {page}: {url}")
        
        try:
            r = requests.get(url, headers=headers, timeout=15)
            if r.status_code != 200:
                print(f"  [!] Failed with status {r.status_code}")
                break
                
            soup = BeautifulSoup(r.text, 'html.parser')
            
            # Selector strategy: Main container usually has class 'search-results' or similar
            # Items have class 'search-result-item'
            items = soup.select('.search-result-item')
            
            # Fallback for different layouts
            if not items:
                items = soup.select('article.card')
            
            if not items:
                # If page has no items, we likely reached the end
                # But check if we are blocked
                if "Access Denied" in r.text or "Cloudflare" in r.text:
                    print("  [!] BLOCKED by protection.")
                    return assessments # Return what we have
                print("  No items found. End of list.")
                break
            
            print(f"    Found {len(items)} items.")
            
            for item in items:
                # Extract Title
                title_node = item.select_one('.search-result-item__title') or item.select_one('h3')
                link_node = item.select_one('a')
                
                if title_node:
                    title = title_node.get_text(strip=True)
                    href = link_node['href'] if link_node else ""
                    
                    if href and not href.startswith('http'):
                        href = "https://www.shl.com" + href
                        
                    # Extract Category
                    cat_node = item.select_one('.search-result-item__category')
                    category = cat_node.get_text(strip=True) if cat_node else "General"
                    
                    # Store
                    assessments.append({
                        "name": title,
                        "url": href,
                        "category": category,
                        "description": title, # Placeholder
                        "job_levels": [],
                        "focus_areas": [category],
                        "test_type": [category]
                    })
            
            page += 1
            time.sleep(1.5) # Polite delay
            
        except Exception as e:
            print(f"  [!] Error on page {page}: {e}")
            break
            
    return assessments

def main():
    print("Starts SHL Full Scraper...")
    all_data = []
    
    # Type 1: Individual Tests (we had these)
    print("\n--- Scraping Type 1 (Individual Tests) ---")
    data1 = scrape_shl_type(1)
    all_data.extend(data1)
    
    # Type 2: Solution Packages (MISSING ones!)
    print("\n--- Scraping Type 2 (Solution Packages) ---")
    data2 = scrape_shl_type(2)
    all_data.extend(data2)
    
    # Deduplicate
    unique_data = {a['url']: a for a in all_data}.values()
    final_list = list(unique_data)
    
    print(f"\nTotal collected: {len(all_data)}")
    print(f"Unique assessments: {len(final_list)}")
    
    if len(final_list) > 0:
        with open('data/shl_assessments.json', 'w', encoding='utf-8') as f:
            json.dump(final_list, f, indent=2)
        print("Saved to data/shl_assessments.json")
    else:
        print("WARNING: No data collected.")

if __name__ == "__main__":
    main()
