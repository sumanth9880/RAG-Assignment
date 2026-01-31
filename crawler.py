"""
Web crawler module for extracting content from websites.
"""

import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Set
import time
import logging
from dataclasses import dataclass
import re

logger = logging.getLogger(__name__)


@dataclass
class CrawledPage:
    """Represents a crawled web page."""
    url: str
    title: str
    content: str
    metadata: Dict[str, any]


class WebCrawler:
    """
    Web crawler for extracting content from websites.
    
    Features:
    - Breadth-first crawling with depth limit
    - URL filtering to stay within domain
    - Duplicate URL detection
    - Rate limiting
    - Content extraction from HTML
    """
    
    def __init__(
        self,
        base_url: str,
        max_pages: int = 50,
        max_depth: int = 3,
        delay: float = 1.0,
        user_agent: str = "RAGBot/1.0"
    ):
        """
        Initialize the web crawler.
        
        Args:
            base_url: Starting URL for crawling
            max_pages: Maximum number of pages to crawl
            max_depth: Maximum depth to crawl from base URL
            delay: Delay between requests in seconds
            user_agent: User-Agent header for requests
        """
        self.base_url = base_url
        self.max_pages = max_pages
        self.max_depth = max_depth
        self.delay = delay
        self.user_agent = user_agent
        
        # Parse base URL to get domain
        parsed = urlparse(base_url)
        self.domain = parsed.netloc
        self.scheme = parsed.scheme
        
        # Track visited URLs
        self.visited_urls: Set[str] = set()
        self.crawled_pages: List[CrawledPage] = []
        
        # Session for connection reuse
        self.session = requests.Session()
        self.session.headers.update({'User-Agent': user_agent})
        
        logger.info(f"Initialized crawler for {base_url} (max_pages={max_pages}, max_depth={max_depth})")
    
    def is_valid_url(self, url: str) -> bool:
        """
        Check if URL should be crawled.
        
        Args:
            url: URL to validate
            
        Returns:
            True if URL should be crawled, False otherwise
        """
        try:
            parsed = urlparse(url)
            
            # Must be HTTP/HTTPS
            if parsed.scheme not in ['http', 'https']:
                return False
            
            # Must be same domain
            if parsed.netloc != self.domain:
                return False
            
            # Skip common non-content URLs
            skip_extensions = [
                '.pdf', '.jpg', '.jpeg', '.png', '.gif', '.svg',
                '.zip', '.tar', '.gz', '.mp4', '.mp3', '.css', '.js'
            ]
            if any(parsed.path.lower().endswith(ext) for ext in skip_extensions):
                return False
            
            # Skip common non-content paths
            skip_patterns = [
                '/download/', '/api/', '/login/', '/logout/',
                '/admin/', '/static/', '/assets/'
            ]
            if any(pattern in parsed.path.lower() for pattern in skip_patterns):
                return False
            
            return True
            
        except Exception as e:
            logger.warning(f"Error validating URL {url}: {e}")
            return False
    
    def normalize_url(self, url: str) -> str:
        """
        Normalize URL to avoid duplicates.
        
        Args:
            url: URL to normalize
            
        Returns:
            Normalized URL
        """
        parsed = urlparse(url)
        # Remove fragment and trailing slash
        normalized = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        normalized = normalized.rstrip('/')
        return normalized
    
    def extract_links(self, html: str, base_url: str) -> List[str]:
        """
        Extract all valid links from HTML content.
        
        Args:
            html: HTML content
            base_url: Base URL for resolving relative links
            
        Returns:
            List of absolute URLs
        """
        soup = BeautifulSoup(html, 'lxml')
        links = []
        
        for tag in soup.find_all('a', href=True):
            href = tag['href']
            # Convert relative URLs to absolute
            absolute_url = urljoin(base_url, href)
            normalized_url = self.normalize_url(absolute_url)
            
            if self.is_valid_url(normalized_url):
                links.append(normalized_url)
        
        return links
    
    def extract_content(self, html: str, url: str) -> CrawledPage:
        """
        Extract meaningful content from HTML.
        
        Args:
            html: HTML content
            url: Page URL
            
        Returns:
            CrawledPage object with extracted content
        """
        soup = BeautifulSoup(html, 'lxml')
        
        # Extract title
        title = ""
        if soup.title:
            title = soup.title.string.strip() if soup.title.string else ""
        
        # Remove unwanted elements
        for tag in soup(['script', 'style', 'nav', 'footer', 'header', 'aside']):
            tag.decompose()
        
        # Extract main content
        # Try to find main content area
        main_content = None
        for selector in ['main', 'article', '[role="main"]', '.content', '#content']:
            main_content = soup.select_one(selector)
            if main_content:
                break
        
        if not main_content:
            main_content = soup.body if soup.body else soup
        
        # Get text content
        text = main_content.get_text(separator='\n', strip=True)
        
        # Clean up text
        # Remove excessive whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)
        text = re.sub(r' +', ' ', text)
        text = text.strip()
        
        # Extract metadata
        metadata = {
            'url': url,
            'title': title,
            'content_length': len(text),
        }
        
        # Extract meta description if available
        meta_desc = soup.find('meta', attrs={'name': 'description'})
        if meta_desc and meta_desc.get('content'):
            metadata['description'] = meta_desc['content']
        
        return CrawledPage(
            url=url,
            title=title,
            content=text,
            metadata=metadata
        )
    
    def crawl_page(self, url: str) -> tuple[CrawledPage, List[str]]:
        """
        Crawl a single page.
        
        Args:
            url: URL to crawl
            
        Returns:
            Tuple of (CrawledPage, list of discovered links)
        """
        try:
            logger.info(f"Crawling: {url}")
            
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            # Extract content
            page = self.extract_content(response.text, url)
            
            # Extract links
            links = self.extract_links(response.text, url)
            
            logger.info(f"Extracted {len(page.content)} chars and {len(links)} links from {url}")
            
            return page, links
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Error crawling {url}: {e}")
            return None, []
        except Exception as e:
            logger.error(f"Unexpected error crawling {url}: {e}")
            return None, []
    
    def crawl(self) -> List[CrawledPage]:
        """
        Perform breadth-first crawl starting from base URL.
        
        Returns:
            List of crawled pages
        """
        # Queue: list of (url, depth) tuples
        queue = [(self.base_url, 0)]
        
        while queue and len(self.crawled_pages) < self.max_pages:
            url, depth = queue.pop(0)
            
            # Skip if already visited
            normalized_url = self.normalize_url(url)
            if normalized_url in self.visited_urls:
                continue
            
            # Skip if max depth exceeded
            if depth > self.max_depth:
                continue
            
            # Mark as visited
            self.visited_urls.add(normalized_url)
            
            # Crawl the page
            page, links = self.crawl_page(normalized_url)
            
            if page and page.content:
                self.crawled_pages.append(page)
            
            # Add discovered links to queue
            for link in links:
                normalized_link = self.normalize_url(link)
                if normalized_link not in self.visited_urls:
                    queue.append((normalized_link, depth + 1))
            
            # Rate limiting
            time.sleep(self.delay)
        
        logger.info(f"Crawling complete. Crawled {len(self.crawled_pages)} pages.")
        return self.crawled_pages
    
    def save_to_json(self, filepath: str):
        """
        Save crawled data to JSON file.
        
        Args:
            filepath: Path to save JSON file
        """
        import json
        
        data = [
            {
                'url': page.url,
                'title': page.title,
                'content': page.content,
                'metadata': page.metadata
            }
            for page in self.crawled_pages
        ]
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(data)} pages to {filepath}")


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    crawler = WebCrawler(
        base_url="https://docs.python.org/3/",
        max_pages=10,
        max_depth=2
    )
    
    pages = crawler.crawl()
    print(f"Crawled {len(pages)} pages")
    
    if pages:
        print(f"\nFirst page sample:")
        print(f"URL: {pages[0].url}")
        print(f"Title: {pages[0].title}")
        print(f"Content preview: {pages[0].content[:200]}...")

