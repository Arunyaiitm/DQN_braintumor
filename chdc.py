class Node:
  def __init__(self, data):
    self.data=data
    self.next=None


class LinkedList:
  def __init__(self):
    self.head=None
# append
  def append(self, data):
    new_node=Node(data)
    if self.head is None:
            self.head = new_node
            return
    temp = self.head
    while temp.next:
        temp = temp.next
    temp.next = new_node

# display
  def display(self):
    temp=self.head
    while temp:
      print(temp.data, end="-->")
      temp=temp.next
    print("none")

# search element
  def search(self, key):
   temp=self.head
   while temp:
      if temp.data==key:
        return True
   temp=temp.next
   return False

# delete element
def delete(self, key):
  temp=self.head

  if temp and temp.data!=key:
    prev=temp
    temp=temp.next

  if temp is None:
    return

  prev.next=temp.next


# reverse

  def reverse(self):
    prev=None
    curr=self.head
    while curr:
      nxt=curr.next
      curr.next=prev
      prev=curr
      curr=nxt
    self.head=prev


ll=LinkedList()
values=[10, 20, 30 ,40, 50]
for i in values:
  ll.append(i)

print("initial linked list")
ll.display()

print("\n search for 30:")
if ll.search(30):
  print("found")
else:
  print("not found")

ll.delete(20)
print("\nLinked List after deleting 20:")
ll.display()

ll.reverse()
print("\nReversed Linked List:")
ll.display()



