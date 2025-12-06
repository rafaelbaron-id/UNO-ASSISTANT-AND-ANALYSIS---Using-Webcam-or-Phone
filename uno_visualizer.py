import pygame
import os
import re
import cv2
import numpy as np
import sys

class UnoVisualizer:
    def __init__(self, cards_folder="card_images", font_path: str = None):
        # Initialize pygame and create a window. Catch and expose errors so
        # running the visualizer standalone prints useful diagnostics.
        try:
            pygame.init()
            self.screen_width = 700
            self.screen_height = 500
            # set_mode may fail if no display is available (headless env)
            self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))
            pygame.display.set_caption("Inventory UNO")
            print("UnoVisualizer: pygame initialized, window created")
            self._ok = True
        except Exception as e:
            # Mark as not OK so callers may skip using the visualizer
            print(f"UnoVisualizer: pygame initialization failed: {e}")
            self._ok = False
        
        # Set up display parameters (safe to set even if pygame init failed)
        self.cards_folder = cards_folder
        self.card_images = {}

        self.card_width = 100
        self.card_height = 150
        self.margin = 10
        self.cards_per_row = 8

        # Colors
        self.background_color = (40, 44, 52)
        self.text_color = (255, 255, 255)

        # Only initialize font and load images if pygame display initialized OK
        self.font_path = font_path
        if self._ok:
            # Try provided font path first (TTF file). If not provided or fails,
            # try common stylized system fonts. Fall back to the default font.
            self.font = None
            self.small_font = None
            try:
                if self.font_path and os.path.exists(self.font_path):
                    self.font = pygame.font.Font(self.font_path, 36)
                    self.small_font = pygame.font.Font(self.font_path, 24)
                    print(f"UnoVisualizer: loaded font from '{self.font_path}'")
                else:
                    # list of nicer stylized font names to try (system-dependent).
                    # These are nicer display fonts; if not available, the code
                    # will fall back to the default pygame font. For guaranteed
                    # results, place a TTF in your project and pass its path.
                    preferred = [
                        'bebas neue', 'montserrat', 'roboto', 'oswald', 'lato',
                        'playfairdisplay', 'lobster', 'impact', 'segoe ui', 'gabriola'
                    ]
                    matched = None
                    for name in preferred:
                        match = pygame.font.match_font(name)
                        if match:
                            matched = match
                            break
                    if matched:
                        try:
                            self.font = pygame.font.Font(matched, 36)
                            self.small_font = pygame.font.Font(matched, 24)
                            print(f"UnoVisualizer: using system font '{matched}'")
                        except Exception:
                            self.font = pygame.font.Font(None, 36)
                            self.small_font = pygame.font.Font(None, 24)
                    else:
                        # fallback to default font
                        self.font = pygame.font.Font(None, 36)
                        self.small_font = pygame.font.Font(None, 24)
            except Exception as e:
                print(f"UnoVisualizer: font init failed: {e}")
                try:
                    self.font = pygame.font.Font(None, 36)
                    self.small_font = pygame.font.Font(None, 24)
                except Exception:
                    self.font = None
                    self.small_font = None

            # Load images now that sizes and font are configured
            self.load_card_images()
        else:
            print("UnoVisualizer: skipping image load because pygame display is not available")

    def _normalize_name(self, s: str) -> str:
        """Normalize a label or filename base to a canonical key.

        Lowercase, replace spaces and non-alphanumeric characters with
        underscores, and collapse repeated underscores.
        """
        if s is None:
            return ''
        s = s.lower()
        # replace any non-alphanumeric character with underscore
        s = re.sub(r'[^0-9a-z]+', '_', s)
        # collapse multiple underscores
        s = re.sub(r'_+', '_', s)
        return s.strip('_')

    def load_card_images(self):
        """Load all card images from the cards folder"""
        if not os.path.exists(self.cards_folder):
            os.makedirs(self.cards_folder)
            print(f"Created {self.cards_folder} directory. Please add your card images there.")
            return

        for file in os.listdir(self.cards_folder):
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                # Use the raw filename (without extension) but normalize the key
                raw_name = os.path.splitext(file)[0]
                card_name = self._normalize_name(raw_name)
                image_path = os.path.join(self.cards_folder, file)
                try:
                    # Load image with alpha support when available
                    image = pygame.image.load(image_path).convert_alpha()
                except Exception as e:
                    print(f"Failed to load image {file}: {e}")
                    continue

                # If image is horizontal (wider than tall), rotate so it becomes vertical
                iw, ih = image.get_width(), image.get_height()
                if iw > ih:
                    # rotate -90 degrees to turn horizontal images into vertical
                    image = pygame.transform.rotate(image, -90)
                    iw, ih = image.get_width(), image.get_height()

                # Scale image to the configured card size (vertical orientation expected)
                try:
                    image = pygame.transform.smoothscale(image, (self.card_width, self.card_height))
                except Exception:
                    # Fallback to regular scale if smoothscale fails
                    image = pygame.transform.scale(image, (self.card_width, self.card_height))

                self.card_images[card_name] = image
                print(f"UnoVisualizer: loaded '{raw_name}' as key '{card_name}' ({len(self.card_images)} images total)")

    def ok(self):
        """Return True if the visualizer successfully initialized a display."""
        return getattr(self, "_ok", False)

    def update_display(self, detections, labels, min_thresh=0.5):
        """Update the display with current detections"""
        self.screen.fill(self.background_color)
        
        # Store each detected card instance, excluding draw cards
        detected_cards = []
        card_counts = {}
        total_cards = 0
        total_stacks = 0
        
        
        print("\nDetected cards:")  # Debug print
        for detection in detections:
            conf = detection.conf.item()
            if conf > min_thresh:
                class_idx = int(detection.cls.item())
                raw_label = labels[class_idx]
                card_name = self._normalize_name(raw_label)
                
                print(f"- Found card: {card_name} (confidence: {conf:.2f})")  # Debug print
                
                # Skip draw cards, decks, and drawing decks
                if (card_name in ['draw_4', 'draw_2', 'draw_four', 'draw_two'] or 
                    'deck' in card_name.lower() or 
                    'drawing' in card_name.lower()):
                    print(f"  Skipping card: {card_name}")  # Debug print
                    continue
                    
                detected_cards.append(card_name)  # Store each instance
                print(f"  Added to inventory: {card_name}")  # Debug print

                if card_name not in card_counts:
                    card_counts[card_name] = 0
                card_counts[card_name] += 1
                total_cards += 1

        # Display cards
        y_offset = 120  # Increased offset to lower the card images
        cards_to_display = len(detected_cards)  # Use total number of card instances
        
        # Draw title
        title = f"Your Inventory (Total: {total_cards})"
        title_surface = self.font.render(title, True, self.text_color)
        title_rect = title_surface.get_rect(centerx=self.screen_width / 2, y=1)
        self.screen.blit(title_surface, title_rect)

        # Calculate total width needed and starting position for all individual cards
        total_width = min((self.card_width + self.margin) * cards_to_display - self.margin,
                         self.screen_width - 2 * self.margin)  # Limit width to screen size
        start_x = (self.screen_width - total_width) // 2
        
        # Calculate spacing between cards (may overlap if too many cards)
        if cards_to_display > 1:
            spacing = min(
                self.card_width + self.margin,  # Normal spacing
                (total_width - self.card_width) / (cards_to_display - 1)  # Compressed spacing if needed
            )
        else:
            spacing = self.card_width + self.margin

        # Draw each individual card instance
        for i, card_name in enumerate(detected_cards):
            x = start_x + i * spacing  # Use calculated spacing
            y = y_offset
            
            # Draw card image if available
            if card_name in self.card_images:
                self.screen.blit(self.card_images[card_name], (x, y))
            else:
                # Draw placeholder if image not available
                pygame.draw.rect(self.screen, (150, 150, 150), 
                              (x, y, self.card_width, self.card_height))

        # Draw card list with counts vertically below the images
        list_start_y = y_offset + self.card_height + 40  # Start below the images
        font_to_use = getattr(self, 'small_font', None) or pygame.font.Font(None, 24)
        line_height = 30  # Space between lines in the list
        
        # Draw a separator line
        pygame.draw.line(self.screen, self.text_color, 
                        (50, list_start_y - 20), 
                        (self.screen_width - 50, list_start_y - 20), 2)

        # Draw card counts as a vertical list inside a bordered box
        list_items = list(card_counts.items())
        name_section_height = max(1, len(list_items)) * line_height

        # Border / box around the list
        box_padding = 12
        box_x = 50
        box_w = self.screen_width - 2 * box_x
        box_y = list_start_y - box_padding - 10
        header_surface = font_to_use.render("Card names", True, self.text_color)
        header_h = header_surface.get_height()
        box_h = header_h + 8 + name_section_height + 2 * box_padding

        # Draw box border
        pygame.draw.rect(self.screen, self.text_color, (box_x, box_y, box_w, box_h), 2)

        # Draw Card Names header
        header_y = box_y + box_padding
        header_rect = header_surface.get_rect(left=box_x + 10, y=header_y)
        self.screen.blit(header_surface, header_rect)

        # Start Y for name lines (leave small gap after header)
        name_start_y = header_y + header_h + 8

        # Draw each card name line inside the box (centered). Color green if count > 1
        for i, (card_name, count) in enumerate(list_items):
            color = (180, 230, 180) if count > 1 else self.text_color
            text = f"{card_name} × {count}"
            text_surface = font_to_use.render(text, True, color)
            y_pos = int(name_start_y + (i * line_height))
            text_rect = text_surface.get_rect(centerx=self.screen_width // 2, y=y_pos)
            self.screen.blit(text_surface, text_rect)

        pygame.display.flip()

    def handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_q:
                    return False
        return True

    def close(self):
        """Clean up pygame"""
        try:
            pygame.quit()
        except Exception:
            pass


if __name__ == '__main__':
    # Simple standalone test: open the visualizer window and run a minimal
    # event loop so you can verify the window appears. This prints any
    # initialization errors which helps debugging on headless systems.
    v = None
    try:
        v = UnoVisualizer()
    except Exception as e:
        print(f"Failed to create UnoVisualizer: {e}")
        sys.exit(1)

    if not v.ok():
        print("UnoVisualizer is not OK (no display). Exiting.")
        sys.exit(1)

    running = True
    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_q:
                    running = False

            # Show a sample inventory for testing
            sample_detections = []
            sample_labels = ['red_0', 'blue_1', 'green_2']  # Sample labels for testing
            v.update_display(sample_detections, sample_labels, 0.5)
            pygame.time.delay(50)
    except Exception as e:
        print(f"Error during visualizer runtime: {e}")
    finally:
        if v:
            v.close()
        print("UnoVisualizer: exited")