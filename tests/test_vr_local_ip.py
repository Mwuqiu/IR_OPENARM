import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'sim'))
from ir_openarm.vr_server import local_ip


class LocalAddressTests(unittest.TestCase):
    def test_macos_prefers_assigned_lan_address_over_virtual_udp_route(self):
        with patch('ir_openarm.vr_server.sys.platform','darwin'),patch('ir_openarm.vr_server.socket.if_nameindex',return_value=[(1,'lo0'),(2,'en0'),(3,'utun8')]),patch('ir_openarm.vr_server.subprocess.run',return_value=SimpleNamespace(stdout='192.168.110.109\n',returncode=0)),patch('ir_openarm.vr_server.socket.socket') as udp:
            self.assertEqual(local_ip(),'192.168.110.109')
            udp.assert_not_called()

    def test_unassigned_physical_interface_uses_udp_fallback(self):
        udp=MagicMock();udp.__enter__.return_value.getsockname.return_value=('192.168.2.3',1234)
        with patch('ir_openarm.vr_server.sys.platform','darwin'),patch('ir_openarm.vr_server.socket.if_nameindex',return_value=[(2,'en0')]),patch('ir_openarm.vr_server.subprocess.run',return_value=SimpleNamespace(stdout='',returncode=1)),patch('ir_openarm.vr_server.socket.socket',return_value=udp):
            self.assertEqual(local_ip(),'192.168.2.3')
