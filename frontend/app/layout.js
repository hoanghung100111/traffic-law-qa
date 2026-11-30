import './styles.css';
import './chat.css';
import './chat-actions.css';

export const metadata = {
  title: 'Tra cứu luật giao thông',
  description: 'Tra cứu quy định giao thông đường bộ Việt Nam và căn cứ liên quan.',
};

export default function RootLayout({ children }) {
  return <html lang="vi"><body>{children}</body></html>;
}
