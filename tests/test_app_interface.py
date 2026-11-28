"""The source picker always starts the full detector and has no CSV controls."""
import unittest
from unittest.mock import patch

from main import launch_app, parse_args


class AppInterfaceTests(unittest.TestCase):
    def test_retired_options_are_unavailable(self):
        args=parse_args([])
        self.assertFalse(hasattr(args,'faces_only'))
        self.assertFalse(hasattr(args,'dataset'))
        self.assertFalse(hasattr(args,'report'))
        self.assertFalse(hasattr(args,'save_images'))

    def test_picker_has_no_support_toggle_or_csv_button_and_starts_hog(self):
        import tkinter as tk
        from tkinter import ttk
        try:
            root=tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f'Tk display unavailable: {exc}')
        root.withdraw()
        def descendants(widget):
            return [child for item in widget.winfo_children()
                    for child in [item,*descendants(item)]]
        def inspect():
            widgets=descendants(root)
            self.assertFalse(any(isinstance(w,ttk.Checkbutton) for w in widgets))
            buttons=[w for w in widgets if isinstance(w,ttk.Button)]
            self.assertEqual({str(w.cget('text')) for w in buttons},{'Chọn file','Bắt đầu','Thoát'})
            hog=next(w for w in widgets if isinstance(w,ttk.Radiobutton) and w.cget('value')=='hog')
            hog.invoke()
            next(w for w in buttons if w.cget('text')=='Bắt đầu').invoke()
        try:
            with patch('tkinter.Tk',return_value=root), \
                 patch.object(root,'mainloop',side_effect=inspect), \
                 patch.object(root,'deiconify'),patch('main.run',return_value=0) as run:
                self.assertEqual(launch_app(),0)
                run.assert_called_once()
                args=run.call_args.args[0]
                self.assertEqual((args.source,args.method),('0','hog'))
                self.assertFalse(hasattr(args,'faces_only'))
        finally:
            root.destroy()


if __name__ == '__main__':
    unittest.main()
