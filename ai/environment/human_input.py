"""Map focused Studio key events into the existing manifest, no global hooks."""
from .env import load_manifest

def action_from_key(keysym,char,state,actions=None):
    actions=load_manifest()[0] if actions is None else actions
    # Ctrl/Alt shortcuts are not part of the current single-key manifest.
    if state & (0x4|0x8|0x20000):
        return None
    special={"Return":"ENTER","Escape":"ESCAPE","Tab":"TAB","BackSpace":"BACKSPACE",
             "Delete":"DELETE","Home":"HOME","End":"END","Prior":"PAGEUP","Next":"PAGEDOWN",
             "Up":"UP","Down":"DOWN","Left":"LEFT","Right":"RIGHT","space":"SPACE",
             "KP_Insert":"KP_0","KP_End":"KP_1","KP_Down":"KP_2","KP_Next":"KP_3",
             "KP_Left":"KP_4","KP_Begin":"KP_5","KP_Right":"KP_6","KP_Home":"KP_7",
             "KP_Up":"KP_8","KP_Prior":"KP_9","KP_Delete":"KP_PERIOD",
             "KP_Decimal":"KP_PERIOD","KP_Add":"KP_PLUS","KP_Subtract":"KP_MINUS",
             "KP_Multiply":"KP_MULTIPLY","KP_Divide":"KP_DIVIDE","KP_Enter":"KP_ENTER"}
    name=special.get(keysym)
    if name is None and (keysym in {f"F{i}" for i in range(1,13)} or
                         keysym in {f"KP_{i}" for i in range(10)}):
        name=keysym
    if name is not None and (state & 1):
        return None  # unsupported Shift+special key combination
    if name is None and len(char)==1 and 32<=ord(char)<=126:
        name="SPACE" if char==" " else char
    return next((a["id"] for a in actions if a["name"]==name),None)

